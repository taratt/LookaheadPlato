"""Validation-only enhanced-student teacher sweep before adaptive retraining."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from lookahead_plato.dataset import ImitationDataset
from lookahead_plato.env import EpisodeConfig, NavigationEnv, clearance
from lookahead_plato.mppi import MPPIConfig, MPPIController
from lookahead_plato.physics import QuadrotorParams
from lookahead_plato.policy import (
    EnhancedTrainConfig, init_enhanced_policy, policy_action, save_policy_checkpoint,
    train_enhanced_supervised, trajectory_validation_split,
)
from lookahead_plato.tasks import read_manifest


SEEDS = (42, 43, 44)
LAMBDAS = (0.0, 10.0, 30.0, 100.0, 300.0)


def _base_policy(campaign: Path, output: Path, seed: int) -> dict[str, jax.Array]:
    dataset = ImitationDataset.load(campaign / f"seed_{seed}" / "bc" / "requested_5000" / "dataset.npz")
    observations, labels = dataset.arrays()
    train_x, train_y, valid_x, valid_y = trajectory_validation_split(
        jnp.asarray(observations), jnp.asarray(labels), np.asarray(dataset.task_ids),
        np.asarray(dataset.episode_ids), np.asarray(dataset.iterations),
    )
    policy = init_enhanced_policy(jax.random.PRNGKey(seed))
    policy, training = train_enhanced_supervised(
        policy, train_x, train_y, valid_x, valid_y, key=jax.random.PRNGKey(seed + 1),
        config=EnhancedTrainConfig(),
    )
    save_policy_checkpoint(
        output / f"seed_{seed}" / "base_bc5k_policy.npz", policy,
        {"seed": seed, "source_dataset": str(campaign / f"seed_{seed}" / "bc" / "requested_5000" / "dataset.npz"),
         "student_variant": "enhanced", "training": training},
    )
    return policy


def _evaluate_teacher(
    policy: dict[str, jax.Array], tasks: list[Any], *, agreement_steps: int, lambda_agree: float, seed: int
) -> dict[str, Any]:
    physics, config = QuadrotorParams(), MPPIConfig(horizon=40, samples=512)
    episodes = []
    for index, task in enumerate(tasks):
        environment = NavigationEnv(task, physics, EpisodeConfig(max_steps=200))
        teacher = MPPIController(
            task, physics, config, seed=seed * 1_000_000 + index,
            student_params=policy,
            agreement_steps=agreement_steps, lambda_agree=lambda_agree,
        )
        state = environment.reset()
        costs: list[float] = []
        agreements: list[float] = []
        latencies: list[float] = []
        minimum_clearance = clearance(state, task, physics)
        while True:
            action, diagnostics = teacher.command(state)
            costs.append(float(diagnostics["best_task_cost"]))
            agreements.append(float(diagnostics.get("best_agreement_mse", 0.0)))
            latencies.append(float(diagnostics["latency_ms"]))
            state, done = environment.step(action)
            minimum_clearance = min(minimum_clearance, clearance(state, task, physics))
            if done.success or done.collision or done.boundary or done.timeout:
                break
        episodes.append({
            "task_id": task.task_id, "success": done.success, "collision": done.collision,
            "boundary": done.boundary, "timeout": done.timeout, "steps": len(costs),
            "minimum_clearance": minimum_clearance, "mean_best_task_cost": float(np.mean(costs)),
            "mean_agreement_mse": float(np.mean(agreements)), "median_planning_ms": float(np.median(latencies)),
        })
    return {
        "successes": sum(bool(row["success"]) for row in episodes), "tasks": len(episodes),
        "success_rate": float(np.mean([row["success"] for row in episodes])),
        "collisions": sum(bool(row["collision"]) for row in episodes),
        "boundaries": sum(bool(row["boundary"]) for row in episodes),
        "timeouts": sum(bool(row["timeout"]) for row in episodes),
        "mean_minimum_clearance": float(np.mean([row["minimum_clearance"] for row in episodes])),
        "mean_task_cost": float(np.mean([row["mean_best_task_cost"] for row in episodes])),
        "mean_agreement_mse": float(np.mean([row["mean_agreement_mse"] for row in episodes])),
        "median_teacher_planning_ms": float(np.median([row["median_planning_ms"] for row in episodes])),
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", type=Path, default=Path("runs/scaled_campaign/main"))
    parser.add_argument("--validation-manifest", type=Path, default=Path("manifests/validation.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/enhanced_campaign/teacher_sweep.json"))
    args = parser.parse_args()
    tasks = read_manifest(args.validation_manifest)
    output = args.output.parent
    results: dict[str, Any] = {"seeds": list(SEEDS), "lambdas": list(LAMBDAS), "tasks": [task.task_id for task in tasks], "results": {}}
    for seed in SEEDS:
        policy = _base_policy(args.campaign, output, seed)
        for method, length in (("plato_l1", 1), ("lookahead_l5", 5)):
            for value in LAMBDAS:
                print(seed, method, value, flush=True)
                results["results"][f"{seed}/{method}/{value:g}"] = _evaluate_teacher(
                    policy, tasks, agreement_steps=length, lambda_agree=value, seed=seed
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
