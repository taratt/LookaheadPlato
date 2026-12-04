"""Offline student architecture/training ablation on saved BC and DAgger data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .dataset import ImitationDataset
from .mppi import MPPIConfig
from .physics import QuadrotorParams
from .policy import (
    EnhancedTrainConfig,
    TrainConfig,
    init_enhanced_policy,
    init_policy,
    policy_action,
    train_enhanced_supervised,
    train_supervised,
    trajectory_validation_split,
)
from .tasks import read_manifest
from .train import evaluate_student


def _mse(params: dict[str, jax.Array], observations: jax.Array, labels: jax.Array) -> float:
    return float(jnp.mean((policy_action(params, observations) - labels) ** 2))


def _distance_metrics(episodes: list[dict[str, Any]], tasks: dict[str, Any]) -> dict[str, float]:
    final_distances = []
    min_distances = []
    for episode in episodes:
        state = np.asarray(episode["state_trace"], dtype=float)
        goal = np.asarray(tasks[episode["task_id"]].goal)
        distances = np.linalg.norm(state[:, (0, 2)] - goal, axis=1)
        final_distances.append(float(distances[-1]))
        min_distances.append(float(distances.min()))
    return {"mean_final_goal_distance": float(np.mean(final_distances)), "mean_min_goal_distance": float(np.mean(min_distances))}


def _run_model(
    kind: str, dataset: ImitationDataset, seed: int, validation_tasks: list[Any]
) -> dict[str, Any]:
    observations, labels = dataset.arrays()
    observation_array, label_array = jnp.asarray(observations), jnp.asarray(labels)
    train_x, train_y, valid_x, valid_y = trajectory_validation_split(
        observation_array, label_array, np.asarray(dataset.task_ids), np.asarray(dataset.episode_ids),
        np.asarray(dataset.iterations),
    )
    if kind == "original":
        params = init_policy(jax.random.PRNGKey(seed))
        started = time.perf_counter()
        initial = _mse(params, valid_x, valid_y)
        params, training = train_supervised(
            params, train_x, train_y, key=jax.random.PRNGKey(seed + 1), config=TrainConfig(epochs=10, batch_size=128),
        )
        curve = [
            {"epoch": 0, "train_mse": _mse(init_policy(jax.random.PRNGKey(seed)), train_x, train_y), "validation_mse": initial},
            {"epoch": 10, "train_mse": training["mse"], "validation_mse": _mse(params, valid_x, valid_y)},
        ]
        training_info: dict[str, Any] = {"epochs_completed": 10, "curve": curve, "best_validation_mse": curve[-1]["validation_mse"]}
    else:
        params = init_enhanced_policy(jax.random.PRNGKey(seed))
        started = time.perf_counter()
        params, training_info = train_enhanced_supervised(
            params, train_x, train_y, valid_x, valid_y, key=jax.random.PRNGKey(seed + 1),
            config=EnhancedTrainConfig(),
        )
    training_seconds = time.perf_counter() - started
    evaluation, episodes = evaluate_student(
        params, validation_tasks, physics=QuadrotorParams(), controller_config=MPPIConfig(horizon=40, samples=512),
        seed=seed * 1000, diagnostic_expert=True,
    )
    return {
        "kind": kind,
        "actual_labels": dataset.size,
        "supervised_split": {"train_examples": int(train_x.shape[0]), "validation_examples": int(valid_x.shape[0]), "unit": "task/episode/iteration trajectory"},
        "training_seconds": training_seconds,
        "training": training_info,
        "evaluation": evaluation,
        "distance": _distance_metrics(episodes, {task.task_id: task for task in validation_tasks}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", type=Path, default=Path("runs/scaled_campaign/main"))
    parser.add_argument("--validation-manifest", type=Path, default=Path("manifests/validation.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/student_ablation/ablation.json"))
    args = parser.parse_args()
    validation_tasks = read_manifest(args.validation_manifest)
    results: list[dict[str, Any]] = []
    for method in ("bc", "dagger"):
        for budget in (5_000, 10_000):
            for seed in (42, 43, 44):
                dataset = ImitationDataset.load(args.campaign / f"seed_{seed}" / method / f"requested_{budget}" / "dataset.npz")
                for kind in ("original", "enhanced"):
                    result = _run_model(kind, dataset, seed, validation_tasks)
                    result.update({"method": method, "requested_budget": budget, "seed": seed})
                    results.append(result)
                    print(method, budget, seed, kind, result["evaluation"]["success_rate"], result["training"]["epochs_completed"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
