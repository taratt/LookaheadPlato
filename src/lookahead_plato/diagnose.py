"""Pre-scale learning diagnostics: MPPI labels and student supervision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from .mppi import MPPIConfig, MPPIController
from .physics import QuadrotorParams, normalize_action
from .policy import TrainConfig, init_policy, policy_action, train_supervised
from .tasks import read_manifest


def _stats(actions: list[np.ndarray]) -> dict[str, object]:
    values = np.asarray(actions)
    return {
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0, ddof=1 if len(values) > 1 else 0).tolist(),
        "rms_deviation": float(np.sqrt(np.mean((values - values.mean(axis=0)) ** 2))),
        "max_pairwise_l2": float(np.max(np.linalg.norm(values[:, None] - values[None, :], axis=-1))),
    }


def _command(controller: MPPIController, state: np.ndarray, physics: QuadrotorParams) -> np.ndarray:
    action, _ = controller.command(jnp.asarray(state))
    return np.asarray(normalize_action(action, physics))


def label_diagnostics(validation_report: Path, validation_manifest: Path, config: MPPIConfig) -> dict[str, object]:
    report = json.loads(validation_report.read_text(encoding="utf-8"))
    tasks = {task.task_id: task for task in read_manifest(validation_manifest)}
    physics = QuadrotorParams()
    # Representative states come from an actual successful expert obstacle flight.
    episode = report["episodes"][0]
    states = np.asarray(episode["state_trace"])
    task = tasks[episode["task_id"]]
    positions = states[:, (0, 2)]
    obstacle = task.obstacles[0]
    clearances = np.linalg.norm(positions - np.asarray((obstacle.x, obstacle.z)), axis=1) - obstacle.radius - physics.body_radius
    closest = int(np.argmin(clearances))
    indices = {
        "hover": 0,
        "acceleration": min(10, len(states) - 1),
        "obstacle_avoidance": closest,
        "recovery": min(closest + 10, len(states) - 1),
        "braking_goal": max(0, len(states) - 5),
    }
    results: dict[str, object] = {}
    for name, index in indices.items():
        state = states[index]
        sampling = [_command(MPPIController(task, physics, config, seed=100 + seed), state, physics) for seed in range(10)]
        warm_started: list[np.ndarray] = []
        # Keep query randomness identical: changes are caused by stored nominal plans.
        for prefix_end in sorted(set((0, max(0, index - 8), index))):
            controller = MPPIController(task, physics, config, seed=777)
            for prefix_state in states[:prefix_end]:
                controller.command(jnp.asarray(prefix_state))
            controller.key = jax.random.PRNGKey(999)
            warm_started.append(_command(controller, state, physics))
        results[name] = {
            "trace_index": index,
            "state": state.tolist(),
            "sampling_variation_fresh_nominal": _stats(sampling),
            "warm_start_variation_fixed_query_key": _stats(warm_started),
        }
    return results


def overfit_diagnostic(dataset_path: Path) -> dict[str, object]:
    data = np.load(dataset_path)
    observations = jnp.asarray(data["observation"][:80])
    labels = jnp.asarray(data["expert_action"][:80])
    policy = init_policy(jax.random.PRNGKey(0))
    initial = jnp.mean((policy_action(policy, observations) - labels) ** 2)
    trained, metrics = train_supervised(
        policy, observations, labels, key=jax.random.PRNGKey(1),
        config=TrainConfig(learning_rate=1e-3, batch_size=80, epochs=5_000),
    )
    parameter_delta = float(
        sum(jnp.sum((before - after) ** 2) for before, after in zip(jax.tree.leaves(policy), jax.tree.leaves(trained)))
    )
    return {
        "examples": int(observations.shape[0]),
        "observation_shape": list(observations.shape),
        "label_shape": list(labels.shape),
        "labels_in_normalized_bounds": bool(jnp.all(jnp.abs(labels) <= 1.0)),
        "initial_mse": float(initial),
        "final_mse": metrics["mse"],
        "final_mean_l2": metrics["mean_l2"],
        "parameter_squared_delta": parameter_delta,
    }


def student_latency_diagnostic(dataset_path: Path) -> dict[str, float]:
    observation = jnp.asarray(np.load(dataset_path)["observation"][0])
    policy = init_policy(jax.random.PRNGKey(123))
    # Compile first; each reported sample synchronizes the actual forward pass.
    jax.block_until_ready(policy_action(policy, observation))
    samples = []
    for _ in range(1_000):
        started = time.perf_counter()
        jax.block_until_ready(policy_action(policy, observation))
        samples.append(1_000_000.0 * (time.perf_counter() - started))
    return {"median_student_inference_us": float(np.median(samples)), "p95_student_inference_us": float(np.percentile(samples, 95))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-report", type=Path, default=Path("runs/expert_validation/validation.json"))
    parser.add_argument("--validation-manifest", type=Path, default=Path("manifests/validation.json"))
    parser.add_argument("--dataset", type=Path, default=Path("runs/bc_dagger_pilot/common_bootstrap.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/diagnostics/pre_scale.json"))
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--optimization-iterations", type=int, default=1)
    parser.add_argument("--latency-only", action="store_true")
    args = parser.parse_args()
    if args.latency_only:
        result = {"latency": student_latency_diagnostic(args.dataset)}
    else:
        expert_config = MPPIConfig(
            horizon=40, samples=args.samples, optimization_iterations=args.optimization_iterations
        )
        result = {
            "expert_config": {"samples": args.samples, "optimization_iterations": args.optimization_iterations},
            "labels": label_diagnostics(args.validation_report, args.validation_manifest, expert_config),
            "overfit": overfit_diagnostic(args.dataset),
            "latency": student_latency_diagnostic(args.dataset),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
