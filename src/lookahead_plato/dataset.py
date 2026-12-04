"""Cumulative, auditable expert-labeled observation dataset."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class ImitationDataset:
    observations: list[np.ndarray] = field(default_factory=list)
    expert_actions: list[np.ndarray] = field(default_factory=list)
    states: list[np.ndarray] = field(default_factory=list)
    executed_actions: list[np.ndarray] = field(default_factory=list)
    task_ids: list[str] = field(default_factory=list)
    episode_ids: list[int] = field(default_factory=list)
    iterations: list[int] = field(default_factory=list)
    controllers: list[str] = field(default_factory=list)

    def append(
        self,
        *,
        observation: np.ndarray,
        expert_action: np.ndarray,
        state: np.ndarray,
        executed_action: np.ndarray,
        task_id: str,
        episode_id: int,
        iteration: int,
        controller: str,
    ) -> None:
        self.observations.append(np.asarray(observation, dtype=np.float32))
        self.expert_actions.append(np.asarray(expert_action, dtype=np.float32))
        self.states.append(np.asarray(state, dtype=np.float32))
        self.executed_actions.append(np.asarray(executed_action, dtype=np.float32))
        self.task_ids.append(task_id)
        self.episode_ids.append(episode_id)
        self.iterations.append(iteration)
        self.controllers.append(controller)

    @property
    def size(self) -> int:
        return len(self.observations)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return np.stack(self.observations), np.stack(self.expert_actions)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            observation=np.stack(self.observations),
            expert_action=np.stack(self.expert_actions),
            state=np.stack(self.states),
            executed_action=np.stack(self.executed_actions),
            task_id=np.asarray(self.task_ids),
            episode_id=np.asarray(self.episode_ids),
            iteration=np.asarray(self.iterations),
            controller=np.asarray(self.controllers),
        )

    @classmethod
    def load(cls, path: Path) -> "ImitationDataset":
        with np.load(path, allow_pickle=False) as archive:
            return cls(
                list(archive["observation"]), list(archive["expert_action"]), list(archive["state"]),
                list(archive["executed_action"]), list(archive["task_id"].astype(str)),
                list(archive["episode_id"]), list(archive["iteration"]), list(archive["controller"].astype(str)),
            )
