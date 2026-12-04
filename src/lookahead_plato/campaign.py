"""Reproducible validation-gated scaled experiments for Lookahead PLATO."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from math import sqrt
from pathlib import Path
import subprocess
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
    load_policy_checkpoint,
    save_policy_checkpoint,
    train_enhanced_supervised,
    train_supervised,
    trajectory_validation_split,
)
from .tasks import NavigationTask, read_manifest
from .train import (
    PILOT_CONFIG,
    collected_state_label_variability,
    collect_steps,
    evaluate_student,
    _copy_dataset,
    run_plato_pilot,
)


SEEDS = (42, 43, 44)
BUDGETS = (1_000, 5_000, 10_000)
METHODS = ("bc", "dagger", "plato_l1", "lookahead_l5")
TRAIN_CONFIG = TrainConfig(epochs=10, batch_size=128)


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _method_settings(method: str, lambdas: dict[str, float], noise_std: float) -> tuple[int, float, float]:
    if method == "plato_l1":
        return 1, lambdas["plato_l1"], 0.0
    if method == "lookahead_l5":
        return 5, lambdas["lookahead_l5"], noise_std
    return 0, 0.0, 0.0


def _bootstrap(
    output: Path, seed: int, train_tasks: list[NavigationTask], physics: QuadrotorParams
) -> ImitationDataset:
    path = output / f"seed_{seed}" / "common_bootstrap.npz"
    if path.exists():
        return ImitationDataset.load(path)
    dataset = ImitationDataset()
    collect_steps(
        dataset, train_tasks, None, method="bc", iteration=0, label_budget=BUDGETS[0],
        seed=seed * 100_000 + 1, physics=physics, controller_config=PILOT_CONFIG,
    )
    dataset.save(path)
    return dataset


def _checkpoint_paths(output: Path, method: str, seed: int, budget: int) -> tuple[Path, Path, Path]:
    root = output / f"seed_{seed}" / method / f"requested_{budget}"
    return root / "policy.npz", root / "dataset.npz", root / "record.json"


def _aggregate(records: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    values = [record["evaluation"][metric] for record in records]
    values = [value for value in values if value is not None]
    array = np.asarray(values, dtype=float)
    return {
        "individual": values,
        "mean": float(array.mean()),
        "sample_std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "standard_error": float(array.std(ddof=1) / sqrt(len(array))) if len(array) > 1 else 0.0,
    }


def _campaign_manifest(
    train_manifest: Path, validation_manifest: Path, lambdas: dict[str, float],
    *, noise_std: float, methods: tuple[str, ...], student_variant: str, budgets: tuple[int, ...],
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    return {
        "revision": _revision(),
        "train_manifest_sha256": _hash(train_manifest),
        "validation_manifest_sha256": _hash(validation_manifest),
        "seeds": seeds,
        "requested_budgets": budgets,
        "methods": methods,
        "expert": asdict(PILOT_CONFIG),
        "student_training": asdict(TRAIN_CONFIG),
        "student_variant": student_variant,
        "lambdas": lambdas,
        "predicted_range_noise_std": noise_std,
        "teacher_stochasticity": "unchanged independent unadapted labeler PRNG and warm start",
    }


def run_scaled_validation(
    output: Path,
    train_manifest: Path,
    validation_manifest: Path,
    lambdas: dict[str, float],
    *,
    noise_std: float = 0.0,
    methods: tuple[str, ...] = METHODS,
    student_variant: str = "original",
    budgets: tuple[int, ...] = BUDGETS,
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    """Train all seed/method runs through shared cumulative requested budgets."""
    train_tasks, validation_tasks = read_manifest(train_manifest), read_manifest(validation_manifest)
    if not all(task.task_id.startswith("train-") for task in train_tasks):
        raise ValueError("training command requires the frozen train split")
    if not all(task.task_id.startswith("validation-") for task in validation_tasks):
        raise ValueError("validation command requires the frozen validation split")
    output.mkdir(parents=True, exist_ok=True)
    manifest = _campaign_manifest(
        train_manifest, validation_manifest, lambdas, noise_std=noise_std, methods=methods,
        student_variant=student_variant, budgets=budgets, seeds=seeds,
    )
    _json(output / "campaign_manifest.json", manifest)
    physics = QuadrotorParams()
    records: list[dict[str, Any]] = []
    for seed in seeds:
        bootstrap = _bootstrap(output, seed, train_tasks, physics)
        for method_index, method in enumerate(methods):
            dataset = _copy_dataset(bootstrap)
            student = (
                init_enhanced_policy(jax.random.PRNGKey(seed))
                if student_variant == "enhanced" else init_policy(jax.random.PRNGKey(seed))
            )
            agreement_steps, lambda_agree, method_noise = _method_settings(method, lambdas, noise_std)
            for round_index, requested_budget in enumerate(budgets):
                policy_path, dataset_path, record_path = _checkpoint_paths(output, method, seed, requested_budget)
                if record_path.exists() and policy_path.exists() and dataset_path.exists():
                    record = _read_json(record_path)
                    restored, metadata = load_policy_checkpoint(policy_path)
                    expected = {
                        "method": method, "seed": seed, "requested_budget": requested_budget,
                        "noise_std": method_noise, "actual_labels": record["actual_labels"],
                    }
                    if all(metadata.get(key) == value for key, value in expected.items()) and all(
                        metadata.get(key) == manifest[key]
                        for key in ("train_manifest_sha256", "validation_manifest_sha256", "lambdas")
                    ):
                        dataset = ImitationDataset.load(dataset_path)
                        student = restored
                        records.append(record)
                        continue
                    raise ValueError(f"incompatible cached checkpoint: {policy_path}")
                before = dataset.size
                if requested_budget > dataset.size:
                    collection_started = time.perf_counter()
                    collection = collect_steps(
                        dataset, train_tasks, None if method == "bc" else student, method=method,
                        iteration=round_index, label_budget=requested_budget - dataset.size,
                        seed=seed * 1_000_000 + method_index * 100_000 + round_index * 1_000,
                        physics=physics, controller_config=PILOT_CONFIG, agreement_steps=agreement_steps,
                        lambda_agree=lambda_agree, predicted_range_noise_std=method_noise,
                    )
                    collection_seconds = time.perf_counter() - collection_started
                else:
                    collection = {"labels": 0, "executed_steps": 0, "training_collisions": 0}
                    collection_seconds = 0.0
                observations, labels = dataset.arrays()
                training_started = time.perf_counter()
                if student_variant == "enhanced":
                    train_x, train_y, valid_x, valid_y = trajectory_validation_split(
                        jnp.asarray(observations), jnp.asarray(labels), np.asarray(dataset.task_ids),
                        np.asarray(dataset.episode_ids), np.asarray(dataset.iterations),
                    )
                    student, training = train_enhanced_supervised(
                        student, train_x, train_y, valid_x, valid_y,
                        key=jax.random.PRNGKey(seed * 10_000 + round_index), config=EnhancedTrainConfig(),
                    )
                else:
                    student, training = train_supervised(
                        student, jnp.asarray(observations), jnp.asarray(labels),
                        key=jax.random.PRNGKey(seed * 10_000 + round_index), config=TRAIN_CONFIG,
                    )
                training_seconds = time.perf_counter() - training_started
                evaluation, episodes = evaluate_student(
                    student, validation_tasks, physics=physics, controller_config=PILOT_CONFIG,
                    seed=seed * 10_000 + method_index * 100 + round_index, diagnostic_expert=True,
                )
                variability = (
                    collected_state_label_variability(
                        dataset, before, train_tasks, physics, PILOT_CONFIG, states_per_method=25
                    )
                    if dataset.size > before else None
                )
                record = {
                    "method": method, "seed": seed, "requested_budget": requested_budget,
                    "actual_labels": dataset.size, "collection": collection,
                    "collection_seconds": collection_seconds, "training": training,
                    "training_seconds": training_seconds, "evaluation": evaluation,
                    "episodes": episodes, "label_variability": variability,
                    "agreement_steps": agreement_steps, "lambda_agree": lambda_agree,
                    "predicted_range_noise_std": method_noise,
                }
                dataset.save(dataset_path)
                save_policy_checkpoint(
                    policy_path, student,
                    {**manifest, "method": method, "seed": seed, "requested_budget": requested_budget,
                     "actual_labels": dataset.size, "noise_std": method_noise},
                )
                _json(record_path, record)
                records.append(record)
    summary: dict[str, Any] = {"manifest": manifest, "records": records, "aggregates": {}}
    for method in methods:
        for budget in budgets:
            subset = [row for row in records if row["method"] == method and row["requested_budget"] == budget]
            summary["aggregates"][f"{method}/{budget}"] = {
                metric: _aggregate(subset, metric)
                for metric in ("success_rate", "collisions", "mean_on_policy_imitation_l2", "median_student_inference_ms")
            }
            summary["aggregates"][f"{method}/{budget}"]["actual_labels"] = [
                row["actual_labels"] for row in subset
            ]
    _json(output / "validation_summary.json", summary)
    return summary


def write_freeze(output: Path, lambdas: dict[str, float]) -> Path:
    """Write an immutable, validation-only release gate for test evaluation."""
    summary = _read_json(output / "validation_summary.json")
    frozen = {
        "validation_summary_sha256": _hash(output / "validation_summary.json"),
        "campaign_manifest": summary["manifest"],
        "lambdas": lambdas,
        "test_selection_prohibited": True,
        "created_from": "validation-only results",
    }
    path = output / "validation_freeze.json"
    _json(path, frozen)
    return path


def run_lambda_sweep(
    output: Path, train_manifest: Path, validation_manifest: Path, *,
    candidates: tuple[float, ...] = (0.0, 10.0, 30.0, 100.0, 300.0),
    student_variant: str = "original",
) -> dict[str, Any]:
    """Bounded validation-only shared-grid lambda selection and confirmation."""
    sweep: dict[str, Any] = {"candidates": candidates, "results": {}, "selection_rule": [
        "maximum validation success", "minimum validation collisions", "minimum validation action L2"
    ]}
    for method in ("plato_l1", "lookahead_l5"):
        rows = []
        for value in candidates:
            result = run_plato_pilot(
                train_manifest, validation_manifest, output / f"{method}_lambda_{value:g}",
                bootstrap_labels=400, iteration_labels=400, iterations=2, lambda_agree=value,
                methods_to_run=(method,), training_seed=42,
                student_variant=student_variant,
            )
            final = result["methods"][method][-1]
            rows.append({"lambda": value, "final": final})
        nonzero = [row for row in rows if row["lambda"] > 0.0]
        selected = sorted(
            nonzero,
            key=lambda row: (
                -row["final"]["evaluation"]["success_rate"],
                row["final"]["evaluation"]["collisions"],
                row["final"]["evaluation"]["mean_on_policy_imitation_l2"],
            ),
        )[0]
        # A second seed confirms the chosen value; it does not trigger reselection.
        confirmation = run_plato_pilot(
            train_manifest, validation_manifest, output / f"{method}_confirm",
            bootstrap_labels=400, iteration_labels=400, iterations=2, lambda_agree=selected["lambda"],
            methods_to_run=(method,), training_seed=43,
            student_variant=student_variant,
        )["methods"][method][-1]
        sweep["results"][method] = {"rows": rows, "selected": selected, "confirmation_seed_43": confirmation}
    sweep["lambdas"] = {method: values["selected"]["lambda"] for method, values in sweep["results"].items()}
    _json(output / "lambda_sweep.json", sweep)
    return sweep


def evaluate_frozen_test(
    output: Path, test_manifest: Path, freeze_path: Path, *, methods: tuple[str, ...] = METHODS
) -> dict[str, Any]:
    freeze = _read_json(freeze_path)
    if freeze["validation_summary_sha256"] != _hash(output / "validation_summary.json"):
        raise ValueError("validation freeze does not match the campaign summary")
    tasks, physics = read_manifest(test_manifest), QuadrotorParams()
    if not all(task.task_id.startswith("test-") for task in tasks):
        raise ValueError("test command requires the frozen held-out test split")
    records: list[dict[str, Any]] = []
    for seed in SEEDS:
        for method in methods:
            for budget in BUDGETS:
                policy_path, _dataset_path, _record_path = _checkpoint_paths(output, method, seed, budget)
                policy, metadata = load_policy_checkpoint(policy_path)
                frozen_manifest = freeze["campaign_manifest"]
                expected = {
                    "method": method, "seed": seed, "requested_budget": budget,
                    "train_manifest_sha256": frozen_manifest["train_manifest_sha256"],
                    "validation_manifest_sha256": frozen_manifest["validation_manifest_sha256"],
                    "lambdas": frozen_manifest["lambdas"],
                }
                if not all(metadata.get(key) == value for key, value in expected.items()):
                    raise ValueError(f"checkpoint provenance mismatch: {policy_path}")
                evaluation, episodes = evaluate_student(
                    policy, tasks, physics=physics, controller_config=PILOT_CONFIG,
                    seed=900_000 + seed, diagnostic_expert=False,
                )
                records.append({
                    "method": method, "seed": seed, "requested_budget": budget,
                    "actual_labels": metadata["actual_labels"], "evaluation": evaluation, "episodes": episodes,
                })
    result = {"freeze": freeze, "records": records, "aggregates": {}}
    for method in methods:
        for budget in BUDGETS:
            subset = [row for row in records if row["method"] == method and row["requested_budget"] == budget]
            result["aggregates"][f"{method}/{budget}"] = {
                metric: _aggregate(subset, metric)
                for metric in ("success_rate", "collisions", "boundaries", "timeouts", "median_student_inference_ms")
            }
    _json(output / "test_summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("validation", "freeze", "test", "sweep", "noise-validation", "noise-test"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, default=Path("manifests/train.json"))
    parser.add_argument("--validation-manifest", type=Path, default=Path("manifests/validation.json"))
    parser.add_argument("--test-manifest", type=Path, default=Path("manifests/test.json"))
    parser.add_argument("--l1-lambda", type=float, default=100.0)
    parser.add_argument("--l5-lambda", type=float, default=100.0)
    parser.add_argument("--predicted-range-noise-std", type=float, default=0.0)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--sweep", type=Path)
    parser.add_argument("--student-variant", choices=("original", "enhanced"), default="original")
    args = parser.parse_args()
    lambdas = {"plato_l1": args.l1_lambda, "lookahead_l5": args.l5_lambda}
    if args.command == "sweep":
        run_lambda_sweep(args.output, args.train_manifest, args.validation_manifest, student_variant=args.student_variant)
    elif args.command == "noise-validation":
        run_scaled_validation(
            args.output, args.train_manifest, args.validation_manifest, lambdas,
            noise_std=args.predicted_range_noise_std, methods=("lookahead_l5",),
            student_variant=args.student_variant,
        )
    elif args.command == "noise-test":
        if args.freeze is None:
            parser.error("--freeze is required for held-out test evaluation")
        evaluate_frozen_test(args.output, args.test_manifest, args.freeze, methods=("lookahead_l5",))
    elif args.command == "validation":
        run_scaled_validation(
            args.output, args.train_manifest, args.validation_manifest, lambdas,
            noise_std=args.predicted_range_noise_std,
            student_variant=args.student_variant,
        )
    elif args.command == "freeze":
        if args.sweep is not None:
            lambdas = _read_json(args.sweep)["lambdas"]
        print(write_freeze(args.output, lambdas))
    else:
        if args.freeze is None:
            parser.error("--freeze is required for held-out test evaluation")
        evaluate_frozen_test(args.output, args.test_manifest, args.freeze)


if __name__ == "__main__":
    main()
