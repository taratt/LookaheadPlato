"""Evaluate unadapted MPPI routes and compare them to matched Lookahead-5 students."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import jax
import matplotlib.pyplot as plt
from matplotlib.patches import Circle as PlotCircle
import numpy as np

from .env import EpisodeConfig, NavigationEnv, clearance
from .mppi import MPPIController
from .physics import QuadrotorParams
from .tasks import NavigationTask, read_manifest
from .train import PILOT_CONFIG


SEEDS = (42, 43, 44)


def _crossing_side(states: list[list[float]], task: NavigationTask) -> tuple[str, float | None]:
    """Interpolate z at the first crossing of the obstacle's x center."""
    center = task.obstacles[0]
    for first, second in zip(states, states[1:], strict=True):
        x0, z0 = first[0], first[2]
        x1, z1 = second[0], second[2]
        if (x0 <= center.x <= x1) or (x1 <= center.x <= x0):
            fraction = 0.0 if x1 == x0 else (center.x - x0) / (x1 - x0)
            crossing_z = z0 + fraction * (z1 - z0)
            return ("above" if crossing_z > center.z else "below"), float(crossing_z)
    return "not_crossed", None


def _flight(task: NavigationTask, seed: int, physics: QuadrotorParams) -> dict[str, Any]:
    environment = NavigationEnv(task, physics, EpisodeConfig(max_steps=200))
    controller = MPPIController(task, physics, PILOT_CONFIG, seed=seed)
    state = environment.reset()
    states = [np.asarray(state).tolist()]
    minimum_clearance = clearance(state, task, physics)
    while True:
        action, _diagnostics = controller.command(state)
        state, done = environment.step(action)
        minimum_clearance = min(minimum_clearance, clearance(state, task, physics))
        states.append(np.asarray(state).tolist())
        if done.success or done.collision or done.boundary or done.timeout:
            break
    side, crossing_z = _crossing_side(states, task)
    return {
        "task_id": task.task_id,
        "seed": seed,
        "success": done.success,
        "collision": done.collision,
        "boundary": done.boundary,
        "timeout": done.timeout,
        "steps": len(states) - 1,
        "min_clearance": minimum_clearance,
        "obstacle": {"x": task.obstacles[0].x, "z": task.obstacles[0].z, "radius": task.obstacles[0].radius},
        "crossing_z_at_obstacle_x": crossing_z,
        "side": side,
        "state_trace": states,
    }


def _summary(flights: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    for group, parity in (("even_obstacle_above", 0), ("odd_obstacle_below", 1)):
        subset = [row for row in flights if int(row["task_id"].rsplit("-", 1)[1]) % 2 == parity]
        result[group] = {
            "flights": len(subset),
            "above": sum(row["side"] == "above" for row in subset),
            "below": sum(row["side"] == "below" for row in subset),
            "not_crossed": sum(row["side"] == "not_crossed" for row in subset),
            "successes": sum(bool(row["success"]) for row in subset),
            "success_rate": float(np.mean([row["success"] for row in subset])),
        }
    return result


def _student_trace(task_id: str, seed: int, root: Path) -> list[list[float]]:
    path = root / f"seed_{seed}" / "lookahead_l5" / "requested_10000" / "record.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    for episode in record["episodes"]:
        if episode["task_id"] == task_id:
            return episode["state_trace"]
    raise ValueError(f"{task_id} is absent from {path}")


def _plot(flights: list[dict[str, Any]], tasks: list[NavigationTask], student_root: Path, output: Path) -> None:
    task_by_id = {task.task_id: task for task in tasks}
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, task_id in zip(axes, ("validation-000", "validation-001"), strict=True):
        task = task_by_id[task_id]
        obstacle = task.obstacles[0]
        axis.add_patch(PlotCircle((obstacle.x, obstacle.z), obstacle.radius, color="black", alpha=0.18, label="obstacle"))
        for seed, color in zip(SEEDS, ("#1f77b4", "#4c9bd3", "#0b4f8a"), strict=True):
            expert = next(row for row in flights if row["task_id"] == task_id and row["seed"] == seed)
            states = np.asarray(expert["state_trace"])
            axis.plot(states[:, 0], states[:, 2], color=color, linewidth=1.6, label=f"expert {seed}")
        for seed, color in zip(SEEDS, ("#ff7f0e", "#ffad5c", "#c95d00"), strict=True):
            states = np.asarray(_student_trace(task_id, seed, student_root))
            axis.plot(states[:, 0], states[:, 2], color=color, linestyle="--", linewidth=1.3, label=f"L5 10k {seed}")
        axis.scatter([0.0, task.goal[0]], [1.15, task.goal[1]], c=("green", "red"), marker="x", s=40, zorder=3)
        axis.set(title=task_id, xlabel="x (m)", xlim=(-0.3, 5.1), ylim=(0.35, 2.0), aspect="equal")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("z (m)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    figure.tight_layout(rect=(0, 0.11, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format="pdf", bbox_inches="tight")
    plt.close(figure)


def run(output: Path, validation_manifest: Path, student_root: Path) -> dict[str, Any]:
    tasks = read_manifest(validation_manifest)
    if len(tasks) != 30 or not all(task.task_id.startswith("validation-") for task in tasks):
        raise ValueError("expected the 30-task validation manifest")
    physics = QuadrotorParams()
    flights = [_flight(task, seed, physics) for task in tasks for seed in SEEDS]
    result = {
        "config": {
            "seeds": SEEDS,
            "unadapted": True,
            "agreement_steps": 0,
            "lambda_agree": 0.0,
            "mppi": {"horizon": PILOT_CONFIG.horizon, "samples": PILOT_CONFIG.samples},
            "validation_tasks": len(tasks),
        },
        "flights": flights,
        "summary": _summary(flights),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "expert_routes.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _plot(flights, tasks, student_root, output / "routes.pdf")
    return result


def print_summary(result: dict[str, Any]) -> None:
    print("group,flights,above,below,not_crossed,success_rate")
    for group, values in result["summary"].items():
        print(
            f"{group},{values['flights']},{values['above']},{values['below']},"
            f"{values['not_crossed']},{100.0 * values['success_rate']:.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/expert_route"))
    parser.add_argument("--validation-manifest", type=Path, default=Path("manifests/validation.json"))
    parser.add_argument("--student-root", type=Path, default=Path("results/matched_horizon"))
    args = parser.parse_args()
    print_summary(run(args.output, args.validation_manifest, args.student_root))


if __name__ == "__main__":
    main()
