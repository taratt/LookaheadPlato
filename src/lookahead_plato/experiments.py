"""Milestone-1 task generation and unadapted-expert validation commands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import jax.numpy as jnp
import numpy as np

from .env import EpisodeConfig, NavigationEnv, clearance
from .mppi import MPPIConfig, MPPIController
from .physics import QuadrotorParams, normalize_action
from .tasks import Circle, NavigationTask, generate_tasks, read_manifest, write_manifest


DEFAULT_MANIFEST_DIR = Path("manifests")
DEFAULT_RUN_DIR = Path("runs/expert_validation")


def generate_manifests(directory: Path = DEFAULT_MANIFEST_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_manifest(generate_tasks("train", 60, 10), directory / "train.json")
    write_manifest(generate_tasks("validation", 30, 1_010), directory / "validation.json")
    write_manifest(generate_tasks("test", 50, 2_010), directory / "test.json")


def _run_episode(task: NavigationTask, *, seed: int, params: QuadrotorParams, config: MPPIConfig, max_steps: int) -> dict[str, object]:
    env = NavigationEnv(task, params, EpisodeConfig(max_steps=max_steps))
    controller = MPPIController(task, params, config, seed)
    state = env.reset()
    states = [np.asarray(state).tolist()]
    actions: list[list[float]] = []
    latencies: list[float] = []
    clearances = [clearance(state, task, params)]
    while True:
        action, diagnostics = controller.command(state)
        state, done = env.step(action)
        states.append(np.asarray(state).tolist())
        actions.append(np.asarray(action).tolist())
        latencies.append(float(diagnostics["latency_ms"]))
        clearances.append(clearance(state, task, params))
        if done.success or done.collision or done.boundary or done.timeout:
            break
    trajectory = np.asarray(states)
    return {
        "task_id": task.task_id,
        "success": done.success,
        "collision": done.collision,
        "boundary": done.boundary,
        "timeout": done.timeout,
        "steps": len(actions),
        "min_clearance": float(np.min(clearances)),
        "median_planning_ms": float(np.median(latencies)),
        "p95_planning_ms": float(np.percentile(latencies, 95)),
        "max_abs_pitch": float(np.max(np.abs(trajectory[:, 4]))),
        "max_speed": float(np.max(np.linalg.norm(trajectory[:, (1, 3)], axis=1))),
        "state_trace": states,
        "action_trace": actions,
    }


def run_smoke(output_dir: Path = DEFAULT_RUN_DIR) -> dict[str, object]:
    params = QuadrotorParams()
    config = MPPIConfig(horizon=40, samples=512)
    hover_task = NavigationTask("hover", 0, (0.0, 0.0, 1.15, 0.0, 0.0, 0.0), (0.0, 1.15), (Circle(3.0, 3.0, 0.2),))
    flight_task = NavigationTask("flight", 1, (0.0, 0.0, 1.15, 0.0, 0.0, 0.0), (3.6, 1.15), (Circle(3.0, 3.0, 0.2),))
    obstacle_task = generate_tasks("single-obstacle", 1, 900)[0]
    results = {
        "settings": {"physics_dt": params.physics_dt, "control_dt": params.control_dt, "horizon": config.horizon, "samples": config.samples},
        "hover": _run_episode(hover_task, seed=1, params=params, config=config, max_steps=60),
        "unobstructed": _run_episode(flight_task, seed=2, params=params, config=config, max_steps=180),
        "single_obstacle": _run_episode(obstacle_task, seed=3, params=params, config=config, max_steps=200),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "smoke.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def validate_expert(manifest: Path, output_dir: Path = DEFAULT_RUN_DIR, *, samples: int = 512, horizon: int = 40, optimization_iterations: int = 1, limit: int | None = None) -> dict[str, object]:
    tasks = read_manifest(manifest)
    if limit is not None:
        tasks = tasks[:limit]
    params = QuadrotorParams()
    config = MPPIConfig(horizon=horizon, samples=samples, optimization_iterations=optimization_iterations)
    started = time.perf_counter()
    episodes = [_run_episode(task, seed=10_000 + index, params=params, config=config, max_steps=200) for index, task in enumerate(tasks)]
    successes = sum(bool(row["success"]) for row in episodes)
    report = {
        "settings": {
            "physics_dt": params.physics_dt,
            "control_dt": params.control_dt,
            "planning_duration_seconds": params.control_dt * horizon,
            "horizon": horizon,
            "samples": samples,
            "unshielded": True,
            "shared_cbf_style_circle_penalty": True,
        },
        "summary": {
            "tasks": len(tasks),
            "successes": successes,
            "success_rate": successes / len(tasks),
            "collisions": sum(bool(row["collision"]) for row in episodes),
            "timeouts": sum(bool(row["timeout"]) for row in episodes),
            "boundaries": sum(bool(row["boundary"]) for row in episodes),
            "worst_clearance": min(float(row["min_clearance"]) for row in episodes),
            "wall_seconds": time.perf_counter() - started,
        },
        "episodes": episodes,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate = subparsers.add_parser("generate-tasks")
    generate.add_argument("--directory", type=Path, default=DEFAULT_MANIFEST_DIR)
    smoke = subparsers.add_parser("smoke-expert")
    smoke.add_argument("--output-dir", type=Path, default=DEFAULT_RUN_DIR)
    validate = subparsers.add_parser("validate-expert")
    validate.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_DIR / "validation.json")
    validate.add_argument("--output-dir", type=Path, default=DEFAULT_RUN_DIR)
    validate.add_argument("--samples", type=int, default=512)
    validate.add_argument("--horizon", type=int, default=40)
    validate.add_argument("--optimization-iterations", type=int, default=1)
    validate.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.command == "generate-tasks":
        generate_manifests(args.directory)
    elif args.command == "smoke-expert":
        print(json.dumps(run_smoke(args.output_dir)["settings"], indent=2))
    else:
        report = validate_expert(
            args.manifest, args.output_dir, samples=args.samples, horizon=args.horizon,
            optimization_iterations=args.optimization_iterations, limit=args.limit,
        )
        print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
