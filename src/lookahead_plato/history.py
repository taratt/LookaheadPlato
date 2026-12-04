"""Causal observation-history construction for history-based student policies."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Hashable

import numpy as np


TrajectoryKey = tuple[str, int, int]


def trajectory_keys(
    task_ids: np.ndarray, episode_ids: np.ndarray, iterations: np.ndarray
) -> list[TrajectoryKey]:
    return [
        (str(task), int(episode), int(iteration))
        for task, episode, iteration in zip(task_ids, episode_ids, iterations, strict=True)
    ]


def build_observation_histories(
    observations: np.ndarray,
    task_ids: np.ndarray,
    episode_ids: np.ndarray,
    iterations: np.ndarray,
    *,
    steps: int = 5,
) -> np.ndarray:
    """Build left-padded causal windows without crossing trajectory boundaries.

    Input row order is retained within each `(task_id, episode_id, iteration)`
    trajectory. Saved datasets append each episode sequentially, so this is the
    only temporal ordering available and it is never inferred across groups.
    """
    if observations.ndim != 2:
        raise ValueError("observations must have shape [N, observation_dim]")
    if steps < 1:
        raise ValueError("steps must be positive")
    if not (
        len(observations) == len(task_ids) == len(episode_ids) == len(iterations)
    ):
        raise ValueError("observation metadata length mismatch")
    grouped: dict[TrajectoryKey, list[int]] = defaultdict(list)
    for index, key in enumerate(trajectory_keys(task_ids, episode_ids, iterations)):
        grouped[key].append(index)
    result = np.empty((len(observations), observations.shape[1] * steps), dtype=np.float32)
    for indices in grouped.values():
        initial = np.asarray(observations[indices[0]], dtype=np.float32)
        window: deque[np.ndarray] = deque([initial.copy() for _ in range(steps)], maxlen=steps)
        for index in indices:
            window.append(np.asarray(observations[index], dtype=np.float32))
            result[index] = np.concatenate(tuple(window), axis=0)
    return result


class ObservationHistoryBuffer:
    """Episode-local causal history for deployment with actual observations."""

    def __init__(self, steps: int = 5) -> None:
        if steps < 1:
            raise ValueError("steps must be positive")
        self.steps = steps
        self._values: deque[np.ndarray] = deque(maxlen=steps)

    def reset(self) -> None:
        self._values.clear()

    def append(self, observation: np.ndarray) -> np.ndarray:
        value = np.asarray(observation, dtype=np.float32)
        if not self._values:
            self._values.extend(value.copy() for _ in range(self.steps))
        self._values.append(value)
        return np.concatenate(tuple(self._values), axis=0)
