"""Render representative student-only flights from a completed imitation pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .tasks import read_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pilot = json.loads(args.pilot.read_text(encoding="utf-8"))
    task = read_manifest(args.manifest)[0]
    methods = list(pilot["methods"])
    figure, axes = plt.subplots(1, len(methods), figsize=(4.5 * len(methods), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for axis, method in zip(axes, methods, strict=True):
        episode = pilot["methods"][method][-1]["episodes"][0]
        states = np.asarray(episode["state_trace"])
        axis.plot(states[:, 0], states[:, 2], label=f"{method} student")
        axis.scatter(states[0, 0], states[0, 2], color="tab:green", label="start")
        axis.scatter(*task.goal, color="tab:purple", marker="*", s=120, label="goal")
        for obstacle in task.obstacles:
            axis.add_patch(plt.Circle((obstacle.x, obstacle.z), obstacle.radius, color="tab:gray", alpha=0.5))
        axis.set(title=f"{method}: {'success' if episode['success'] else 'failure'}", xlabel="x [m]", aspect="equal")
    axes[0].set_ylabel("z [m]")
    axes[0].legend(loc="best")
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
