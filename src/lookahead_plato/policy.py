"""Small deterministic JAX student policy and supervised Adam training."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from .physics import QuadrotorParams, normalize_action


Params = dict[str, jax.Array]
LossName = Literal["mse", "huber"]
OBSERVATION_SCALES = jnp.array(
    # body vx/vz, sin/cos, pitch rate, 16 ranges, goal direction, goal distance
    (5.0, 5.0, 1.0, 1.0, 10.0, *([1.0] * 19)),
    dtype=jnp.float32,
)


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 1e-3
    batch_size: int = 256
    epochs: int = 10


@dataclass(frozen=True)
class EnhancedTrainConfig:
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    max_epochs: int = 200
    plateau_factor: float = 0.5
    plateau_patience: int = 10
    minimum_learning_rate: float = 1e-5
    early_stopping_patience: int = 25
    gradient_clip_norm: float = 1.0


def init_policy(key: jax.Array, params: QuadrotorParams = QuadrotorParams()) -> Params:
    """Initialize 24→64→64→2 MLP with mean output at normalized hover."""
    keys = jax.random.split(key, 3)
    he = lambda key, fan_in, fan_out: jax.random.normal(key, (fan_in, fan_out)) * jnp.sqrt(2.0 / fan_in)
    hover = normalize_action(jnp.array((params.hover_rotor_thrust, params.hover_rotor_thrust)), params)
    return {
        "w1": he(keys[0], 24, 64),
        "b1": jnp.zeros(64),
        "w2": he(keys[1], 64, 64),
        "b2": jnp.zeros(64),
        "w3": jax.random.normal(keys[2], (64, 2)) * 1e-3,
        "b3": jnp.arctanh(hover),
    }


def init_enhanced_policy(key: jax.Array, params: QuadrotorParams = QuadrotorParams()) -> Params:
    """24→128 SiLU→128 SiLU→64 SiLU→2 Tanh student, initialized at hover."""
    return init_silu_policy(key, input_dim=24, hidden_dims=(128, 128, 64), params=params)


def init_silu_policy(
    key: jax.Array,
    *,
    input_dim: int,
    hidden_dims: tuple[int, int, int],
    params: QuadrotorParams = QuadrotorParams(),
) -> Params:
    """Initialize a configurable three-hidden-layer SiLU policy at hover."""
    keys = jax.random.split(key, 4)
    he = lambda subkey, fan_in, fan_out: jax.random.normal(subkey, (fan_in, fan_out)) * jnp.sqrt(2.0 / fan_in)
    hover = normalize_action(jnp.array((params.hover_rotor_thrust, params.hover_rotor_thrust)), params)
    first, second, third = hidden_dims
    return {
        "w1": he(keys[0], input_dim, first), "b1": jnp.zeros(first),
        "w2": he(keys[1], first, second), "b2": jnp.zeros(second),
        "w3": he(keys[2], second, third), "b3": jnp.zeros(third),
        "w4": jax.random.normal(keys[3], (third, 2)) * 1e-3, "b4": jnp.arctanh(hover),
    }


def parameter_count(params: Params) -> int:
    """Return the exact number of learned scalar parameters."""
    return int(sum(np.prod(value.shape) for value in params.values()))


def policy_action(params: Params, observations: jax.Array) -> jax.Array:
    """Evaluate a legacy or configurable SiLU policy on raw observations."""
    input_dim = params["w1"].shape[0]
    if input_dim % OBSERVATION_SCALES.shape[0] != 0:
        raise ValueError(f"policy input dimension {input_dim} is not a multiple of 24")
    scales = jnp.tile(OBSERVATION_SCALES, input_dim // OBSERVATION_SCALES.shape[0])
    normalized_observations = observations / scales
    if "w4" in params:
        x = jax.nn.silu(normalized_observations @ params["w1"] + params["b1"])
        x = jax.nn.silu(x @ params["w2"] + params["b2"])
        x = jax.nn.silu(x @ params["w3"] + params["b3"])
        return jnp.tanh(x @ params["w4"] + params["b4"])
    x = jax.nn.relu(normalized_observations @ params["w1"] + params["b1"])
    x = jax.nn.relu(x @ params["w2"] + params["b2"])
    return jnp.tanh(x @ params["w3"] + params["b3"])


def _adam_init(params: Params) -> tuple[Params, Params, jax.Array]:
    zero = jax.tree.map(jnp.zeros_like, params)
    return zero, zero, jnp.array(0)


def _loss(params: Params, observations: jax.Array, labels: jax.Array) -> jax.Array:
    return jnp.mean((policy_action(params, observations) - labels) ** 2)


_value_and_grad = jax.jit(jax.value_and_grad(_loss))


def supervised_loss(
    params: Params,
    observations: jax.Array,
    labels: jax.Array,
    *,
    loss_name: LossName = "mse",
    huber_delta: float = 0.2,
) -> jax.Array:
    """Mean elementwise MSE or Huber loss over both normalized action dimensions."""
    residual = policy_action(params, observations) - labels
    if loss_name == "mse":
        return jnp.mean(residual**2)
    if loss_name == "huber":
        absolute = jnp.abs(residual)
        quadratic = jnp.minimum(absolute, huber_delta)
        linear = absolute - quadratic
        return jnp.mean(0.5 * quadratic**2 + huber_delta * linear)
    raise ValueError(f"unknown supervised loss {loss_name!r}")


def supervised_metrics(params: Params, observations: jax.Array, labels: jax.Array) -> dict[str, float]:
    """Comparable regression metrics independent of the training objective."""
    residual = policy_action(params, observations) - labels
    return {
        "mse": float(jnp.mean(residual**2)),
        "mae": float(jnp.mean(jnp.abs(residual))),
        "mean_action_l2": float(jnp.mean(jnp.linalg.norm(residual, axis=-1))),
    }


@jax.jit
def _full_batch_adam(
    params: Params, observations: jax.Array, labels: jax.Array, learning_rate: float, epochs: int
) -> Params:
    """Compile a full-batch fitting loop so pilot training is not Python-dispatch bound."""
    moment1, moment2, initial_step = _adam_init(params)

    def body(_epoch: int, carry: tuple[Params, Params, Params, jax.Array]) -> tuple[Params, Params, Params, jax.Array]:
        current, first, second, step = carry
        _loss_value, gradients = jax.value_and_grad(_loss)(current, observations, labels)
        step += 1
        first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, gradients)
        second = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, second, gradients)
        correction1, correction2 = 1.0 - 0.9**step, 1.0 - 0.999**step
        current = jax.tree.map(
            lambda p, m, v: p - learning_rate * (m / correction1) / (jnp.sqrt(v / correction2) + 1e-8),
            current, first, second,
        )
        return current, first, second, step

    return jax.lax.fori_loop(0, epochs, body, (params, moment1, moment2, initial_step))[0]


def train_supervised(
    params: Params,
    observations: jax.Array,
    labels: jax.Array,
    *,
    key: jax.Array,
    config: TrainConfig = TrainConfig(),
) -> tuple[Params, dict[str, float]]:
    """Train a persistent policy on the full cumulative dataset."""
    if config.batch_size >= observations.shape[0]:
        params = _full_batch_adam(params, observations, labels, config.learning_rate, config.epochs)
        final_loss = _loss(params, observations, labels)
        l2 = jnp.mean(jnp.linalg.norm(policy_action(params, observations) - labels, axis=-1))
        return params, {"mse": float(final_loss), "mean_l2": float(l2)}
    moment1, moment2, step = _adam_init(params)
    count = observations.shape[0]
    for _epoch in range(config.epochs):
        key, permutation_key = jax.random.split(key)
        permutation = jax.random.permutation(permutation_key, count)
        for start in range(0, count, config.batch_size):
            indices = permutation[start : start + config.batch_size]
            loss, gradients = _value_and_grad(params, observations[indices], labels[indices])
            step += 1
            moment1 = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, moment1, gradients)
            moment2 = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, moment2, gradients)
            correction1, correction2 = 1.0 - 0.9**step, 1.0 - 0.999**step
            params = jax.tree.map(
                lambda p, m, v: p - config.learning_rate * (m / correction1) / (jnp.sqrt(v / correction2) + 1e-8),
                params,
                moment1,
                moment2,
            )
    final_loss = _loss(params, observations, labels)
    l2 = jnp.mean(jnp.linalg.norm(policy_action(params, observations) - labels, axis=-1))
    return params, {"mse": float(final_loss), "mean_l2": float(l2)}


def trajectory_validation_masks(
    task_ids: np.ndarray,
    episode_ids: np.ndarray,
    iterations: np.ndarray,
    *,
    validation_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic trajectory-level train and validation masks."""
    import hashlib
    groups = np.asarray([
        int(hashlib.sha256(f"{task}:{episode}:{iteration}".encode()).hexdigest()[:8], 16) % 10_000
        for task, episode, iteration in zip(task_ids, episode_ids, iterations, strict=True)
    ])
    validation_mask = groups < int(validation_fraction * 10_000)
    # Degenerate tiny datasets are not used by the ablation, but retain a valid split.
    if not validation_mask.any() or validation_mask.all():
        validation_mask = np.arange(len(groups)) % 5 == 0
    train_mask = ~validation_mask
    return train_mask, validation_mask


def trajectory_validation_split(
    observations: jax.Array, labels: jax.Array, task_ids: np.ndarray, episode_ids: np.ndarray,
    iterations: np.ndarray, *, validation_fraction: float = 0.2,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Deterministic group split: no trajectory contributes transitions to both splits."""
    train_mask, validation_mask = trajectory_validation_masks(
        task_ids, episode_ids, iterations, validation_fraction=validation_fraction
    )
    return observations[train_mask], labels[train_mask], observations[validation_mask], labels[validation_mask]


def train_enhanced_supervised(
    params: Params,
    train_observations: jax.Array,
    train_labels: jax.Array,
    validation_observations: jax.Array,
    validation_labels: jax.Array,
    *,
    key: jax.Array,
    config: EnhancedTrainConfig = EnhancedTrainConfig(),
    loss_name: LossName = "mse",
    huber_delta: float = 0.2,
) -> tuple[Params, dict[str, object]]:
    """AdamW with clipping, plateau decay, early stopping, and best-val restore."""
    if loss_name not in ("mse", "huber"):
        raise ValueError(f"unknown supervised loss {loss_name!r}")
    loss_and_grad = jax.jit(
        jax.value_and_grad(
            lambda model, inputs, targets: supervised_loss(
                model, inputs, targets, loss_name=loss_name, huber_delta=huber_delta
            )
        )
    )
    moment1, moment2, step = _adam_init(params)
    count = train_observations.shape[0]
    learning_rate = config.learning_rate
    best_params = jax.tree.map(lambda value: value.copy(), params)
    best_loss = float(loss_and_grad(params, validation_observations, validation_labels)[0])
    plateau_epochs = 0
    bad_epochs = 0
    curve: list[dict[str, float]] = []
    for epoch in range(config.max_epochs):
        key, permutation_key = jax.random.split(key)
        permutation = jax.random.permutation(permutation_key, count)
        for start in range(0, count, config.batch_size):
            indices = permutation[start:start + config.batch_size]
            _loss_value, gradients = loss_and_grad(params, train_observations[indices], train_labels[indices])
            norm = jnp.sqrt(sum(jnp.sum(gradient**2) for gradient in jax.tree.leaves(gradients)))
            scale = jnp.minimum(1.0, config.gradient_clip_norm / (norm + 1e-8))
            gradients = jax.tree.map(lambda gradient: gradient * scale, gradients)
            step += 1
            moment1 = jax.tree.map(lambda moment, gradient: 0.9 * moment + 0.1 * gradient, moment1, gradients)
            moment2 = jax.tree.map(lambda moment, gradient: 0.999 * moment + 0.001 * gradient**2, moment2, gradients)
            correction1, correction2 = 1.0 - 0.9**step, 1.0 - 0.999**step
            params = jax.tree.map(
                lambda value, first, second: (
                    value * (1.0 - learning_rate * config.weight_decay)
                    - learning_rate * (first / correction1) / (jnp.sqrt(second / correction2) + 1e-8)
                ),
                params, moment1, moment2,
            )
        train_objective = float(loss_and_grad(params, train_observations, train_labels)[0])
        validation_objective = float(loss_and_grad(params, validation_observations, validation_labels)[0])
        train_metrics = supervised_metrics(params, train_observations, train_labels)
        validation_metrics = supervised_metrics(params, validation_observations, validation_labels)
        curve.append({
            "epoch": epoch + 1,
            "learning_rate": learning_rate,
            "train_objective": train_objective,
            "validation_objective": validation_objective,
            "train_mse": train_metrics["mse"],
            "validation_mse": validation_metrics["mse"],
            "train_mae": train_metrics["mae"],
            "validation_mae": validation_metrics["mae"],
            "train_action_l2": train_metrics["mean_action_l2"],
            "validation_action_l2": validation_metrics["mean_action_l2"],
        })
        if validation_objective < best_loss - 1e-8:
            best_loss = validation_objective
            best_params = jax.tree.map(lambda value: value.copy(), params)
            plateau_epochs = 0
            bad_epochs = 0
        else:
            plateau_epochs += 1
            bad_epochs += 1
            if plateau_epochs >= config.plateau_patience:
                learning_rate = max(config.minimum_learning_rate, learning_rate * config.plateau_factor)
                plateau_epochs = 0
            if bad_epochs >= config.early_stopping_patience:
                break
    return best_params, {
        "best_validation_objective": best_loss,
        "best_validation_mse": supervised_metrics(best_params, validation_observations, validation_labels)["mse"],
        "loss_name": loss_name,
        "huber_delta": huber_delta if loss_name == "huber" else None,
        "epochs_completed": len(curve),
        "curve": curve,
        "final_learning_rate": learning_rate,
    }


def save_policy_checkpoint(path: Path, params: Params, metadata: dict[str, object]) -> None:
    """Persist a policy and immutable provenance for resumable experiment runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np_metadata = json.dumps({**metadata, "parameter_names": sorted(params)}, sort_keys=True)
    np.savez_compressed(path, **{name: np.asarray(value) for name, value in params.items()}, metadata=np_metadata)


def load_policy_checkpoint(path: Path) -> tuple[Params, dict[str, object]]:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        names = metadata.get("parameter_names", ("w1", "b1", "w2", "b2", "w3", "b3"))
        params = {name: jnp.asarray(archive[name]) for name in names}
    return params, metadata
