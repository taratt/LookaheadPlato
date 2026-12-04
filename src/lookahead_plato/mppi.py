"""Bounded batched MPPI adapted from the JAX MPPI-CBF notebook.

The planner samples and executes direct rotor thrusts only.  CBF-style circle
penalties are soft terms in the common optimization objective; no external
filter, shield, or low-level attitude controller is applied.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import time
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from .physics import QuadrotorParams, control_step, denormalize_action, normalize_action
from .observations import observe, observe_arrays, predict_observation
from .policy import Params, policy_action
from .tasks import NavigationTask


@dataclass(frozen=True)
class MPPIConfig:
    horizon: int = 40
    samples: int = 768
    optimization_iterations: int = 1
    temperature: float = 3.0
    noise_std: float = 0.32
    goal_weight: float = 6.0
    terminal_goal_weight: float = 120.0
    velocity_weight: float = 1.5
    pitch_weight: float = 1.5
    control_weight: float = 0.03
    obstacle_margin: float = 0.12
    obstacle_weight: float = 500.0
    collision_weight: float = 20_000.0


@dataclass(frozen=True)
class Rollout:
    cost: jax.Array
    states: jax.Array
    normalized_actions: jax.Array
    min_clearance: jax.Array


def _task_arrays(task: NavigationTask) -> tuple[jax.Array, jax.Array, jax.Array]:
    centers = jnp.asarray([(circle.x, circle.z) for circle in task.obstacles], dtype=jnp.float32)
    radii = jnp.asarray([circle.radius for circle in task.obstacles], dtype=jnp.float32)
    return jnp.asarray(task.goal, dtype=jnp.float32), centers, radii


def _single_rollout(state: jax.Array, normalized_actions: jax.Array, goal: jax.Array, centers: jax.Array, radii: jax.Array, params: QuadrotorParams, config: MPPIConfig) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    def step(carry: tuple[jax.Array, jax.Array, jax.Array], action: jax.Array):
        current, cost, min_clearance = carry
        position = current[jnp.array((0, 2))]
        clearance = jnp.min(jnp.linalg.norm(position[None, :] - centers, axis=1) - radii - params.body_radius)
        goal_error = jnp.sum((position - goal) ** 2)
        stage = config.goal_weight * goal_error
        stage += config.velocity_weight * jnp.sum(current[jnp.array((1, 3))] ** 2)
        stage += config.pitch_weight * current[4] ** 2
        stage += config.control_weight * jnp.sum(action**2)
        deficit = jnp.maximum(config.obstacle_margin - clearance, 0.0)
        stage += config.obstacle_weight * deficit**2
        stage += jnp.where(clearance < 0.0, config.collision_weight * (1.0 - clearance) ** 2, 0.0)
        next_state = control_step(current, denormalize_action(action, params), params)
        return (next_state, cost + stage, jnp.minimum(min_clearance, clearance)), current

    (final_state, running_cost, min_clearance), pre_states = jax.lax.scan(
        step, (state, jnp.array(0.0), jnp.array(jnp.inf)), normalized_actions
    )
    terminal = config.terminal_goal_weight * jnp.sum((final_state[jnp.array((0, 2))] - goal) ** 2)
    terminal += 5.0 * jnp.sum(final_state[jnp.array((1, 3))] ** 2) + 5.0 * final_state[4] ** 2
    states = jnp.concatenate((pre_states, final_state[None, :]), axis=0)
    return running_cost + terminal, states, normalized_actions, min_clearance


@lru_cache(maxsize=None)
def _base_rollout_kernel(params: QuadrotorParams, config: MPPIConfig) -> Callable[..., tuple[jax.Array, ...]]:
    """One compiled dynamic-geometry kernel per physics/controller configuration."""
    return jax.jit(
        jax.vmap(
            lambda controls, state, goal, centers, radii: _single_rollout(
                state, controls, goal, centers, radii, params, config
            ),
            in_axes=(0, None, None, None, None),
        )
    )


@lru_cache(maxsize=None)
def _single_rollout_kernel(params: QuadrotorParams, config: MPPIConfig) -> Callable[..., tuple[jax.Array, ...]]:
    """Compiled base-cost diagnostic shared across all task geometries."""
    return jax.jit(
        lambda state, controls, goal, centers, radii: _single_rollout(
            state, controls, goal, centers, radii, params, config
        )
    )


@lru_cache(maxsize=None)
def _adapted_rollout_kernel(
    params: QuadrotorParams, config: MPPIConfig, agreement_steps: int, lambda_agree: float
) -> Callable[..., tuple[jax.Array, ...]]:
    """Shared dynamic task/student kernel; parameters are runtime PyTree inputs."""
    base = _base_rollout_kernel(params, config)
    length = min(agreement_steps, config.horizon)

    def kernel(
        candidates: jax.Array, state: jax.Array, goal: jax.Array, centers: jax.Array, radii: jax.Array,
        student_params: Params, future_range_noise: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        costs, states, normalized_actions, min_clearances = base(candidates, state, goal, centers, radii)
        current_action = policy_action(student_params, observe_arrays(state, goal, centers, radii))
        expected = jnp.broadcast_to(current_action, (candidates.shape[0], 1, 2))
        if length > 1:
            future_states = states[:, 1:length, :].reshape((-1, states.shape[-1]))
            repeated_noise = jnp.broadcast_to(
                future_range_noise[None, :, :],
                (candidates.shape[0], length - 1, future_range_noise.shape[-1]),
            ).reshape((-1, future_range_noise.shape[-1]))
            future_observations = observe_arrays(future_states, goal, centers, radii)
            future_observations = future_observations.at[:, 5:21].set(
                jnp.clip(future_observations[:, 5:21] + repeated_noise, 0.0, 1.0)
            )
            future_actions = policy_action(student_params, future_observations).reshape(
                (candidates.shape[0], length - 1, 2)
            )
            expected = jnp.concatenate((expected, future_actions), axis=1)
        errors = normalized_actions[:, :length, :] - expected
        agreement = lambda_agree * jnp.sum(errors**2, axis=(1, 2)) / length
        return costs + agreement, states, normalized_actions, min_clearances

    return jax.jit(kernel)


class MPPIController:
    """Stateful warm-start and PRNG owner; instantiate one per expert role."""

    def __init__(
        self,
        task: NavigationTask,
        params: QuadrotorParams = QuadrotorParams(),
        config: MPPIConfig = MPPIConfig(),
        seed: int = 0,
        *,
        student_actions: Callable[[jax.Array], jax.Array] | None = None,
        student_params: Params | None = None,
        agreement_steps: int = 0,
        lambda_agree: float = 0.0,
        predicted_range_noise_std: float = 0.0,
    ):
        self.task, self.params, self.config = task, params, config
        self.goal, self.centers, self.radii = _task_arrays(task)
        self.key = jax.random.PRNGKey(seed)
        if lambda_agree > 0.0 and (student_actions is None and student_params is None or agreement_steps < 1):
            raise ValueError("adapted MPPI requires a student policy and at least one agreement step")
        self.agreement_steps = agreement_steps
        self.lambda_agree = lambda_agree
        self.predicted_range_noise_std = predicted_range_noise_std
        self._uses_agreement = (student_actions is not None or student_params is not None) and lambda_agree > 0.0
        self._student_actions = student_actions
        self._student_params = student_params
        hover = normalize_action(jnp.array((params.hover_rotor_thrust, params.hover_rotor_thrust)), params)
        self.nominal = jnp.tile(hover[None, :], (config.horizon, 1))
        base_rollout_batch = _base_rollout_kernel(self.params, self.config)
        if (student_actions is None and student_params is None) or lambda_agree == 0.0:
            self._rollout_batch = base_rollout_batch
        elif student_params is not None:
            self._rollout_batch = _adapted_rollout_kernel(
                self.params, self.config, agreement_steps, lambda_agree
            )
        else:
            length = min(agreement_steps, config.horizon)

            def adapted_rollout_batch(
                candidates: jax.Array, state: jax.Array, future_range_noise: jax.Array
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                costs, states, normalized_actions, min_clearances = base_rollout_batch(
                    candidates, state, self.goal, self.centers, self.radii
                )
                # The observed current state is shared by every candidate, so
                # evaluate it once. Future predicted observations/actions are
                # flattened across the [K, L-1] batch on device.
                current_action = student_actions(observe(state, task))
                expected = jnp.broadcast_to(current_action, (candidates.shape[0], 1, 2))
                if length > 1:
                    future_states = states[:, 1:length, :].reshape((-1, states.shape[-1]))
                    repeated_noise = jnp.broadcast_to(
                        future_range_noise[None, :, :],
                        (candidates.shape[0], length - 1, future_range_noise.shape[-1]),
                    ).reshape((-1, future_range_noise.shape[-1]))
                    future_observations = jax.vmap(
                        lambda predicted, noise: predict_observation(predicted, task, range_noise=noise)
                    )(future_states, repeated_noise)
                    future_actions = student_actions(future_observations).reshape((candidates.shape[0], length - 1, 2))
                    expected = jnp.concatenate((expected, future_actions), axis=1)
                errors = normalized_actions[:, :length, :] - expected
                agreement = lambda_agree * jnp.sum(errors**2, axis=(1, 2)) / length
                return costs + agreement, states, normalized_actions, min_clearances

            self._rollout_batch = jax.jit(adapted_rollout_batch)

    def reset(self, seed: int) -> None:
        self.key = jax.random.PRNGKey(seed)
        hover = normalize_action(jnp.array((self.params.hover_rotor_thrust, self.params.hover_rotor_thrust)), self.params)
        self.nominal = jnp.tile(hover[None, :], (self.config.horizon, 1))

    def command(self, state: jax.Array) -> tuple[jax.Array, dict[str, object]]:
        """Run one bounded MPPI update and return a physical two-rotor command."""
        started = time.perf_counter()
        future_noise = None
        agreement_length = min(self.agreement_steps, self.config.horizon)
        if self._uses_agreement:
            if self.predicted_range_noise_std > 0.0:
                if agreement_length > 1:
                    self.key, noise_key = jax.random.split(self.key)
                    future_noise = jax.random.normal(noise_key, (agreement_length - 1, 16)) * self.predicted_range_noise_std
                else:
                    future_noise = jnp.zeros((0, 16))
            else:
                future_noise = jnp.zeros((agreement_length - 1, 16))
        for _iteration in range(self.config.optimization_iterations):
            self.key, sample_key = jax.random.split(self.key)
            noise = jax.random.normal(sample_key, (self.config.samples, self.config.horizon, 2)) * self.config.noise_std
            candidates = jnp.clip(self.nominal[None, :, :] + noise, -1.0, 1.0)
            candidates = candidates.at[0].set(self.nominal)
            if future_noise is None:
                costs, states, sampled_actions, min_clearances = self._rollout_batch(
                    candidates, jnp.asarray(state, dtype=jnp.float32), self.goal, self.centers, self.radii
                )
            elif self._student_params is not None:
                costs, states, sampled_actions, min_clearances = self._rollout_batch(
                    candidates, jnp.asarray(state, dtype=jnp.float32), self.goal, self.centers, self.radii,
                    self._student_params, future_noise,
                )
            else:
                costs, states, sampled_actions, min_clearances = self._rollout_batch(
                    candidates, jnp.asarray(state, dtype=jnp.float32), future_noise
                )
            costs = jax.block_until_ready(costs)
            weights = jax.nn.softmax(-(costs - jnp.min(costs)) / self.config.temperature)
            updated = jnp.sum(weights[:, None, None] * candidates, axis=0)
            self.nominal = jnp.clip(updated, -1.0, 1.0)
        latency_ms = (time.perf_counter() - started) * 1_000.0
        action_normalized = self.nominal[0]
        self.nominal = jnp.concatenate((self.nominal[1:], self.nominal[-1:]), axis=0)
        best = int(jax.device_get(jnp.argmin(costs)))
        base_best_cost, _base_states, _base_actions, _base_clearance = _single_rollout_kernel(self.params, self.config)(
            jnp.asarray(state, dtype=jnp.float32), sampled_actions[best],
            self.goal, self.centers, self.radii,
        )
        diagnostics: dict[str, object] = {
            "latency_ms": latency_ms,
            "best_cost": float(jax.device_get(costs[best])),
            "best_task_cost": float(jax.device_get(base_best_cost)),
            "mean_cost": float(jax.device_get(jnp.mean(costs))),
            "best_min_clearance": float(jax.device_get(min_clearances[best])),
            "best_states": jax.device_get(states[best]),
            "best_normalized_actions": jax.device_get(sampled_actions[best]),
        }
        if self._uses_agreement:
            length = min(self.agreement_steps, self.config.horizon)
            agreement_states = states[best, :length]
            current_observation = observe(jnp.asarray(state), self.task)
            predicted_observations = [current_observation]
            for index in range(1, length):
                noise = future_noise[index - 1] if future_noise is not None else jnp.zeros(16)
                predicted_observations.append(
                    predict_observation(agreement_states[index], self.task, range_noise=noise)
                )
            observations = jnp.stack(predicted_observations)
            predicted_actions = (
                policy_action(self._student_params, observations)
                if self._student_params is not None else self._student_actions(observations)
            )
            agreement_errors = sampled_actions[best, :length] - predicted_actions
            diagnostics["best_agreement_mse"] = float(jax.device_get(jnp.sum(agreement_errors**2) / length))
        return denormalize_action(action_normalized, self.params), diagnostics

    def with_config(self, **changes: object) -> "MPPIController":
        return MPPIController(self.task, self.params, replace(self.config, **changes), seed=0)


def agreement_cost(
    pre_action_states: jax.Array,
    normalized_actions: jax.Array,
    student_actions: Callable[[jax.Array], jax.Array],
    observation_fn: Callable[[jax.Array], jax.Array],
    *,
    agreement_steps: int,
    lambda_agree: float,
) -> jax.Array:
    """Lookahead hook: compare each bounded action at its pre-action state.

    This function is intentionally controller-agnostic.  A later adapted
    teacher supplies predicted observations for states 1..L-1 and the measured
    observation at index zero, while the unadapted expert calls no agreement
    code when ``lambda_agree == 0``.
    """
    if lambda_agree == 0.0:
        return jnp.array(0.0)
    length = min(agreement_steps, normalized_actions.shape[0])
    observations = jax.vmap(observation_fn)(pre_action_states[:length])
    errors = normalized_actions[:length] - student_actions(observations)
    return lambda_agree * jnp.sum(errors**2) / length
