"""Matched-horizon agreement experiment using the established campaign primitives."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from math import sqrt
from pathlib import Path
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .campaign import _copy_dataset, _hash, _json, _revision
from .dataset import ImitationDataset
from .physics import QuadrotorParams
from .policy import (
    EnhancedTrainConfig,
    init_enhanced_policy,
    parameter_count,
    save_policy_checkpoint,
    supervised_metrics,
    train_enhanced_supervised,
    trajectory_validation_split,
)
from .tasks import NavigationTask, read_manifest
from .train import (
    PILOT_CONFIG,
    collect_steps,
    collected_state_label_variability,
    evaluate_student,
)


ARMS = {
    "no_agreement": {"method": "plato_l1", "agreement_steps": 1, "lambda_agree": 0.0},
    "plato_l1": {"method": "plato_l1", "agreement_steps": 1, "lambda_agree": 100.0},
    "lookahead_l5": {"method": "lookahead_l5", "agreement_steps": 5, "lambda_agree": 100.0},
}
DEFAULT_SEEDS = (42, 43, 44)
DEFAULT_BUDGETS = (1_000, 5_000, 10_000)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bootstrap(
    output: Path, seed: int, train_tasks: list[NavigationTask], physics: QuadrotorParams, *, labels: int
) -> tuple[ImitationDataset, dict[str, object], Path, str]:
    """Create the seed's only bootstrap once, then return the immutable artifact."""
    path = output / f"seed_{seed}" / "common_bootstrap.npz"
    metadata_path = output / f"seed_{seed}" / "common_bootstrap.json"
    if path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        actual_hash = _sha256(path)
        if metadata["sha256"] != actual_hash:
            raise ValueError(f"bootstrap hash mismatch: {path}")
        return ImitationDataset.load(path), metadata["collection"], path, actual_hash

    dataset = ImitationDataset()
    collection = collect_steps(
        dataset, train_tasks, None, method="bc", iteration=0, label_budget=labels,
        seed=seed * 1_000_000 + 1, physics=physics, controller_config=PILOT_CONFIG,
    )
    dataset.save(path)
    digest = _sha256(path)
    _json(metadata_path, {
        "seed": seed,
        "actual_labels": dataset.size,
        "collection": collection,
        "sha256": digest,
        "labeler_stream_seed": seed * 1_000_000 + 1,
    })
    return dataset, collection, path, digest


def _verify_bootstrap_prefix(dataset: ImitationDataset, bootstrap: ImitationDataset) -> None:
    """Prove every arm starts with the exact saved bootstrap transitions."""
    count = bootstrap.size
    if dataset.size < count:
        raise ValueError("arm dataset is smaller than its bootstrap")
    for current, common in zip(
        (dataset.observations, dataset.expert_actions, dataset.states, dataset.executed_actions),
        (bootstrap.observations, bootstrap.expert_actions, bootstrap.states, bootstrap.executed_actions),
        strict=True,
    ):
        if not all(np.array_equal(a, b) for a, b in zip(current[:count], common, strict=True)):
            raise ValueError("arm dataset bootstrap prefix differs from common bootstrap")
    if (
        dataset.task_ids[:count] != bootstrap.task_ids
        or dataset.episode_ids[:count] != bootstrap.episode_ids
        or dataset.iterations[:count] != bootstrap.iterations
        or dataset.controllers[:count] != bootstrap.controllers
    ):
        raise ValueError("arm dataset bootstrap metadata differs from common bootstrap")


def _record_paths(output: Path, seed: int, arm: str, budget: int) -> tuple[Path, Path, Path]:
    root = output / f"seed_{seed}" / arm / f"requested_{budget}"
    return root / "policy.npz", root / "dataset.npz", root / "record.json"


def _aggregate(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    values = [float(row["evaluation"][field]) for row in rows]
    array = np.asarray(values)
    return {
        "per_seed": values,
        "mean": float(array.mean()),
        "sample_std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
    }


def _manifest(
    train_manifest: Path, validation_manifest: Path, *, seeds: tuple[int, ...],
    budgets: tuple[int, ...], validation_task_count: int, bootstrap_labels: int,
) -> dict[str, Any]:
    return {
        "revision": _revision(),
        "experiment": "matched_agreement_horizon",
        "train_manifest_sha256": _hash(train_manifest),
        "validation_manifest_sha256": _hash(validation_manifest),
        "validation_task_count": validation_task_count,
        "test_manifest_accessed": False,
        "seeds": seeds,
        "requested_budgets": budgets,
        "bootstrap_labels": bootstrap_labels,
        "arms": ARMS,
        "expert": asdict(PILOT_CONFIG),
        "student": {
            "variant": "enhanced",
            "architecture": [24, 128, 128, 64, 2],
            "activation": "SiLU",
            "optimizer": "AdamW",
            "training": asdict(EnhancedTrainConfig()),
        },
        "shared_random_streams": {
            "bootstrap_labeler": "seed * 1_000_000 + 1",
            "per_round_labeler": "seed * 1_000_000 + 10_000 + round_index * 1_000",
            "student_initialization": "seed",
            "student_training": "seed * 10_000 + round_index",
            "validation_evaluation": "seed * 10_000 + round_index",
        },
        "predicted_range_noise_std": 0.0,
    }


def run_matched_horizon(
    output: Path,
    train_manifest: Path = Path("manifests/train.json"),
    validation_manifest: Path = Path("manifests/validation.json"),
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    validation_task_count: int = 30,
) -> dict[str, Any]:
    """Run seed-matched no-agreement, PLATO-1, and Lookahead-5 arms."""
    if not budgets or budgets[0] != 1_000 or tuple(sorted(budgets)) != budgets:
        raise ValueError("budgets must be ordered and start with the shared 1,000-label bootstrap")
    train_tasks = read_manifest(train_manifest)
    validation_tasks = read_manifest(validation_manifest)
    if not all(task.task_id.startswith("train-") for task in train_tasks):
        raise ValueError("expected the frozen train manifest")
    if not all(task.task_id.startswith("validation-") for task in validation_tasks):
        raise ValueError("expected the frozen validation manifest")
    if validation_task_count > len(validation_tasks):
        raise ValueError("requested more validation tasks than the manifest contains")
    validation_tasks = validation_tasks[:validation_task_count]
    physics = QuadrotorParams()
    output.mkdir(parents=True, exist_ok=True)
    manifest = _manifest(
        train_manifest, validation_manifest, seeds=seeds, budgets=budgets,
        validation_task_count=validation_task_count, bootstrap_labels=budgets[0],
    )
    _json(output / "campaign_manifest.json", manifest)
    records: list[dict[str, Any]] = []

    for seed in seeds:
        bootstrap, bootstrap_collection, bootstrap_path, bootstrap_hash = _bootstrap(
            output, seed, train_tasks, physics, labels=budgets[0],
        )
        for arm, settings in ARMS.items():
            run_started = time.perf_counter()
            dataset = _copy_dataset(bootstrap)
            _verify_bootstrap_prefix(dataset, bootstrap)
            student = init_enhanced_policy(jax.random.PRNGKey(seed))
            collection_history: list[dict[str, object]] = []
            for round_index, requested_budget in enumerate(budgets):
                policy_path, dataset_path, record_path = _record_paths(output, seed, arm, requested_budget)
                before = dataset.size
                if requested_budget > dataset.size:
                    collection_started = time.perf_counter()
                    collection = collect_steps(
                        dataset, train_tasks, student, method=str(settings["method"]), iteration=round_index,
                        label_budget=requested_budget - dataset.size,
                        # Deliberately arm-independent to match labeler randomness.
                        seed=seed * 1_000_000 + 10_000 + round_index * 1_000,
                        physics=physics, controller_config=PILOT_CONFIG,
                        agreement_steps=int(settings["agreement_steps"]),
                        lambda_agree=float(settings["lambda_agree"]),
                    )
                    collection_seconds = time.perf_counter() - collection_started
                    variability = collected_state_label_variability(
                        dataset, before, train_tasks, physics, PILOT_CONFIG, states_per_method=25,
                    )
                else:
                    collection = {
                        "labels": 0, "executed_steps": 0, "training_collisions": 0,
                        "collisions_per_1000_steps": 0.0, "median_label_ms": None,
                        "median_execution_controller_ms": None,
                        "agreement_steps": settings["agreement_steps"],
                        "lambda_agree": settings["lambda_agree"],
                        "predicted_range_noise_std": 0.0,
                    }
                    collection_seconds = 0.0
                    variability = collected_state_label_variability(
                        dataset, 0, train_tasks, physics, PILOT_CONFIG, states_per_method=25,
                    )
                collection_history.append(collection)
                _verify_bootstrap_prefix(dataset, bootstrap)
                observations, labels = dataset.arrays()
                train_x, train_y, valid_x, valid_y = trajectory_validation_split(
                    jnp.asarray(observations), jnp.asarray(labels), np.asarray(dataset.task_ids),
                    np.asarray(dataset.episode_ids), np.asarray(dataset.iterations),
                )
                training_started = time.perf_counter()
                student, training = train_enhanced_supervised(
                    student, train_x, train_y, valid_x, valid_y,
                    key=jax.random.PRNGKey(seed * 10_000 + round_index),
                    config=EnhancedTrainConfig(),
                )
                training_seconds = time.perf_counter() - training_started
                evaluation, episodes = evaluate_student(
                    student, validation_tasks, physics=physics, controller_config=PILOT_CONFIG,
                    # Deliberately arm-independent to match validation randomness.
                    seed=seed * 10_000 + round_index, diagnostic_expert=True,
                )
                supervised = {
                    "train": supervised_metrics(student, train_x, train_y),
                    "validation": supervised_metrics(student, valid_x, valid_y),
                }
                dataset.save(dataset_path)
                dataset_hash = _sha256(dataset_path)
                cumulative_steps = sum(int(item["executed_steps"]) for item in collection_history)
                cumulative_collisions = sum(int(item["training_collisions"]) for item in collection_history)
                record = {
                    "method": settings["method"],
                    "arm": arm,
                    "seed": seed,
                    "requested_budget": requested_budget,
                    "actual_labels": dataset.size,
                    "collection": collection,
                    "collection_history": collection_history.copy(),
                    "cumulative_training_collisions_per_1000_steps": (
                        1_000.0 * cumulative_collisions / cumulative_steps if cumulative_steps else 0.0
                    ),
                    "collection_seconds": collection_seconds,
                    "training": training,
                    "training_seconds": training_seconds,
                    "evaluation": evaluation,
                    "episodes": episodes,
                    "label_variability": variability,
                    "supervised_metrics": supervised,
                    "agreement_steps": settings["agreement_steps"],
                    "lambda_agree": settings["lambda_agree"],
                    "predicted_range_noise_std": 0.0,
                    "dataset_hashes": {
                        "common_bootstrap_path": str(bootstrap_path),
                        "common_bootstrap_sha256": bootstrap_hash,
                        "checkpoint_dataset_sha256": dataset_hash,
                        "bootstrap_prefix_verified": True,
                    },
                    "latencies": {
                        "median_label_ms": collection["median_label_ms"],
                        "median_execution_controller_ms": collection["median_execution_controller_ms"],
                        "median_student_inference_ms": evaluation["median_student_inference_ms"],
                        "p95_student_inference_ms": evaluation["p95_student_inference_ms"],
                    },
                    "elapsed_arm_run_seconds": time.perf_counter() - run_started,
                }
                save_policy_checkpoint(policy_path, student, {**manifest, **{
                    "arm": arm, "method": settings["method"], "seed": seed,
                    "requested_budget": requested_budget, "actual_labels": dataset.size,
                    "common_bootstrap_sha256": bootstrap_hash, "checkpoint_dataset_sha256": dataset_hash,
                }})
                _json(record_path, record)
                records.append(record)
            _json(output / f"seed_{seed}" / arm / "run_runtime.json", {
                "seed": seed, "arm": arm, "runtime_seconds": time.perf_counter() - run_started,
                "budgets": budgets,
            })

    summary = {"manifest": manifest, "records": records, "aggregates": {}}
    for arm in ARMS:
        for budget in budgets:
            subset = [row for row in records if row["arm"] == arm and row["requested_budget"] == budget]
            summary["aggregates"][f"{arm}/{budget}"] = {
                metric: _aggregate(subset, metric)
                for metric in ("success_rate", "collisions", "boundaries", "timeouts", "mean_on_policy_imitation_l2")
            }
            summary["aggregates"][f"{arm}/{budget}"]["training_collisions_per_1000_steps"] = [
                row["cumulative_training_collisions_per_1000_steps"] for row in subset
            ]
    _json(output / "validation_summary.json", summary)
    return summary


def print_summary(output: Path) -> None:
    """Print the requested per-arm/per-budget validation table."""
    summary = json.loads((output / "validation_summary.json").read_text(encoding="utf-8"))
    print(
        "arm,budget,per_seed_successes,mean_success_pct,sd_success_pct,"
        "collisions,boundary_exits,timeouts,on_policy_l2,training_collisions_per_1000_steps"
    )
    for arm in ARMS:
        for budget in summary["manifest"]["requested_budgets"]:
            rows = [
                row for row in summary["records"]
                if row["arm"] == arm and row["requested_budget"] == budget
            ]
            successes = [100.0 * row["evaluation"]["success_rate"] for row in rows]
            mean = np.mean(successes)
            sd = np.std(successes, ddof=1) if len(successes) > 1 else 0.0
            mean_metric = lambda name: float(np.mean([row["evaluation"][name] for row in rows]))
            collision_rate = float(np.mean([row["cumulative_training_collisions_per_1000_steps"] for row in rows]))
            print(
                f"{arm},{budget},{'|'.join(f'{value:.1f}%' for value in successes)},"
                f"{mean:.1f}±{sd:.1f},{mean_metric('collisions'):.2f},"
                f"{mean_metric('boundaries'):.2f},{mean_metric('timeouts'):.2f},"
                f"{mean_metric('mean_on_policy_imitation_l2'):.4f},{collision_rate:.3f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "summary"))
    parser.add_argument("--output", type=Path, default=Path("results/matched_horizon"))
    parser.add_argument("--smoke", action="store_true", help="Run seed 42 through 1k then 2k on five validation tasks.")
    args = parser.parse_args()
    if args.command == "summary":
        print_summary(args.output)
        return
    if args.smoke:
        run_matched_horizon(args.output, seeds=(42,), budgets=(1_000, 2_000), validation_task_count=5)
    else:
        run_matched_horizon(args.output)
    print_summary(args.output)


if __name__ == "__main__":
    main()
