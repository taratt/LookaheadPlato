"""Minimal trajectory/control visualisation for expert-validation records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .tasks import read_manifest


def plot_episode(report_path: Path, manifest_path: Path, task_id: str, output_path: Path) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    episode = next(row for row in report["episodes"] if row["task_id"] == task_id)
    task = next(item for item in read_manifest(manifest_path) if item.task_id == task_id)
    states = np.asarray(episode["state_trace"])
    actions = np.asarray(episode["action_trace"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (axis, control) = plt.subplots(1, 2, figsize=(10, 4))
    axis.plot(states[:, 0], states[:, 2], label="expert trajectory")
    axis.scatter(states[0, 0], states[0, 2], color="tab:green", label="start")
    axis.scatter(task.goal[0], task.goal[1], color="tab:purple", marker="*", s=120, label="goal")
    for obstacle in task.obstacles:
        axis.add_patch(plt.Circle((obstacle.x, obstacle.z), obstacle.radius, color="tab:gray", alpha=0.5))
    axis.set(xlabel="horizontal position [m]", ylabel="vertical position [m]", aspect="equal", title=task_id)
    axis.legend()
    time = np.arange(len(actions)) * 0.05
    control.plot(time, actions[:, 0], label="left rotor")
    control.plot(time, actions[:, 1], label="right rotor")
    control.set(xlabel="time [s]", ylabel="thrust [N]", title="direct rotor commands")
    control.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--task-id", default="validation-000")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot_episode(args.report, args.manifest, args.task_id, args.output)


if __name__ == "__main__":
    main()
