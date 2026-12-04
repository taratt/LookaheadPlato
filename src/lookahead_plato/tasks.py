"""Deterministic, geometry-only navigation task manifests."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Circle:
    x: float
    z: float
    radius: float


@dataclass(frozen=True)
class NavigationTask:
    task_id: str
    seed: int
    initial_state: tuple[float, float, float, float, float, float]
    goal: tuple[float, float]
    obstacles: tuple[Circle, ...]
    bounds: tuple[float, float, float, float] = (-0.75, 5.75, 0.15, 4.75)


def _distance_to_segment(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    delta = end - start
    fraction = np.clip(np.dot(point - start, delta) / np.dot(delta, delta), 0.0, 1.0)
    return float(np.linalg.norm(point - (start + fraction * delta)))


def generate_tasks(split: str, count: int, seed: int, *, body_radius: float = 0.20) -> list[NavigationTask]:
    """Generate a fixed-seed family of feasible single-circle navigation tasks.

    Obstacles are deliberately placed close enough to the nominal straight path
    to require obstacle-aware planning, while a top/bottom route remains open.
    This is geometry-only generation; no controller outcome is used for filtering.
    """
    rng = np.random.default_rng(seed)
    tasks: list[NavigationTask] = []
    start = np.array((0.0, 1.15))
    goal = np.array((4.5, 1.15))
    for index in range(count):
        side = -1.0 if index % 2 else 1.0
        center = np.array((rng.uniform(1.65, 2.85), 1.15 + side * rng.uniform(0.05, 0.22)))
        radius = float(rng.uniform(0.34, 0.42))
        # These assertions establish geometric feasibility without observing a controller.
        assert np.linalg.norm(center - start) > radius + body_radius + 0.35
        assert np.linalg.norm(center - goal) > radius + body_radius + 0.75
        assert _distance_to_segment(center, start, goal) < radius + body_radius
        tasks.append(
            NavigationTask(
                task_id=f"{split}-{index:03d}",
                seed=seed + index,
                initial_state=(0.0, 0.0, 1.15, 0.0, 0.0, 0.0),
                goal=(float(goal[0]), float(goal[1])),
                obstacles=(Circle(float(center[0]), float(center[1]), radius),),
            )
        )
    return tasks


def write_manifest(tasks: list[NavigationTask], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(task) for task in tasks], indent=2), encoding="utf-8")


def read_manifest(path: Path) -> list[NavigationTask]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        NavigationTask(
            task_id=row["task_id"],
            seed=row["seed"],
            initial_state=tuple(row["initial_state"]),
            goal=tuple(row["goal"]),
            obstacles=tuple(Circle(**circle) for circle in row["obstacles"]),
            bounds=tuple(row["bounds"]),
        )
        for row in rows
    ]
