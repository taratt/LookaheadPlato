"""Validation-only learnability ablations on saved imitation datasets."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from math import sqrt
from pathlib import Path
import time
from typing import Any, Literal

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from .dataset import ImitationDataset
from .history import build_observation_histories
from .mppi import MPPIConfig
from .physics import QuadrotorParams
from .policy import (
    EnhancedTrainConfig, init_enhanced_policy, init_silu_policy, load_policy_checkpoint,
    parameter_count, save_policy_checkpoint, supervised_metrics, train_enhanced_supervised,
    trajectory_validation_masks,
)
from .tasks import read_manifest
from .train import evaluate_student


SEEDS = (42, 43, 44)
METHODS = ("bc", "dagger")
PLATO_METHODS = ("plato_l1", "lookahead_l5")
ALL_METHODS = (*METHODS, *PLATO_METHODS)
BUDGETS = (5_000, 10_000)
SUPPORTED_BUDGETS = (1_000, *BUDGETS)
VARIANTS = ("enhanced_baseline", "larger_mlp", "huber_delta_0_2", "observation_history")


@dataclass(frozen=True)
class VariantConfig:
    name: str
    input_dim: int
    hidden_dims: tuple[int, int, int]
    loss_name: Literal["mse", "huber"]
    huber_delta: float | None = None
    history_steps: int = 1


VARIANT_CONFIGS = {
    "enhanced_baseline": VariantConfig("enhanced_baseline", 24, (128, 128, 64), "mse"),
    "larger_mlp": VariantConfig("larger_mlp", 24, (256, 256, 128), "mse"),
    "huber_delta_0_2": VariantConfig("huber_delta_0_2", 24, (128, 128, 64), "huber", 0.2),
    "observation_history": VariantConfig("observation_history", 120, (128, 128, 64), "mse", history_steps=5),
}
SELECTED_PLATO_DATASET_ROOTS = {
    "plato_l1": {
        1_000: Path("runs/enhanced_campaign/lambda_training_optimized_v2/plato_l1_lambda_10"),
        5_000: Path("runs/enhanced_campaign/lambda_training_optimized_v2/plato_l1_lambda_10"),
        10_000: Path("runs/enhanced_campaign/priority_10k"),
    },
    "lookahead_l5": {
        1_000: Path("runs/enhanced_campaign/lambda_training_optimized_v2/lookahead_l5_lambda_100"),
        5_000: Path("runs/enhanced_campaign/lambda_training_optimized_v2/lookahead_l5_lambda_100"),
        10_000: Path("runs/enhanced_campaign/priority_10k"),
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def _aggregate(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    return {
        "individual": values,
        "mean": float(array.mean()),
        "sample_std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "standard_error": float(array.std(ddof=1) / sqrt(len(array))) if len(array) > 1 else 0.0,
    }


def resolve_dataset_path(campaign: Path, method: str, budget: int, seed: int, *, profile: str = "bc_dagger") -> Path:
    if profile == "bc_dagger":
        if method not in METHODS:
            raise ValueError(f"{method} is unavailable in the BC/DAgger profile")
        root = campaign
    elif profile == "selected_plato":
        if method not in PLATO_METHODS:
            raise ValueError(f"{method} is unavailable in the selected PLATO profile")
        root = SELECTED_PLATO_DATASET_ROOTS[method][budget]
    else:
        raise ValueError(f"unknown dataset profile {profile!r}")
    path = root / f"seed_{seed}" / method / f"requested_{budget}" / "dataset.npz"
    if not path.exists():
        raise FileNotFoundError(f"saved dataset is unavailable: {path}")
    return path


def _variant_dict(variant: VariantConfig) -> dict[str, Any]:
    value = asdict(variant)
    value["hidden_dims"] = list(variant.hidden_dims)
    return value


def _tensors(dataset: ImitationDataset, variant: VariantConfig) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    observations, labels = dataset.arrays()
    task_ids, episode_ids, iterations = map(np.asarray, (dataset.task_ids, dataset.episode_ids, dataset.iterations))
    train_mask, valid_mask = trajectory_validation_masks(task_ids, episode_ids, iterations)
    def histories(mask: np.ndarray) -> np.ndarray:
        if variant.history_steps == 1:
            return observations[mask]
        return build_observation_histories(
            observations[mask], task_ids[mask], episode_ids[mask], iterations[mask], steps=variant.history_steps
        )
    return jnp.asarray(histories(train_mask)), jnp.asarray(labels[train_mask]), jnp.asarray(histories(valid_mask)), jnp.asarray(labels[valid_mask])


def _init(variant: VariantConfig, seed: int) -> dict[str, jax.Array]:
    key = jax.random.PRNGKey(seed)
    return init_enhanced_policy(key) if variant.name == "enhanced_baseline" else init_silu_policy(
        key, input_dim=variant.input_dim, hidden_dims=variant.hidden_dims
    )


def _paths(output: Path, method: str, budget: int, seed: int, variant: str) -> tuple[Path, Path]:
    root = output / method / f"requested_{budget}" / f"seed_{seed}" / variant
    return root / "policy.npz", root / "record.json"


def run_one(*, output: Path, dataset_path: Path, variant: VariantConfig, method: str, budget: int, seed: int,
            validation_tasks: list[Any], validation_hash: str) -> dict[str, Any]:
    policy_path, record_path = _paths(output, method, budget, seed, variant.name)
    source_hash = _sha256(dataset_path)
    if record_path.exists() and policy_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["dataset_sha256"] == source_hash and record["variant"]["name"] == variant.name:
            load_policy_checkpoint(policy_path)
            return record
        raise ValueError(f"incompatible cached record: {record_path}")
    dataset = ImitationDataset.load(dataset_path)
    train_x, train_y, valid_x, valid_y = _tensors(dataset, variant)
    params = _init(variant, seed)
    started = time.perf_counter()
    params, training = train_enhanced_supervised(
        params, train_x, train_y, valid_x, valid_y, key=jax.random.PRNGKey(seed + 1),
        config=EnhancedTrainConfig(), loss_name=variant.loss_name, huber_delta=variant.huber_delta or 0.2,
    )
    evaluation, episodes = evaluate_student(
        params, validation_tasks, physics=QuadrotorParams(), controller_config=MPPIConfig(horizon=40, samples=512),
        seed=seed * 1_000, diagnostic_expert=True, history_steps=variant.history_steps,
    )
    record = {
        "method": method, "requested_budget": budget, "seed": seed, "variant": _variant_dict(variant),
        "dataset_path": str(dataset_path), "dataset_sha256": source_hash,
        "validation_manifest_sha256": validation_hash, "actual_labels": dataset.size,
        "parameter_count": parameter_count(params),
        "supervised_split": {"train_examples": int(train_x.shape[0]), "validation_examples": int(valid_x.shape[0]),
                             "unit": "task/episode/iteration trajectory"},
        "training_seconds": time.perf_counter() - started, "training": training,
        "supervised_metrics": {"train": supervised_metrics(params, train_x, train_y),
                               "validation": supervised_metrics(params, valid_x, valid_y)},
        "evaluation": evaluation, "episodes": episodes,
    }
    save_policy_checkpoint(policy_path, params, {"variant": variant.name, "dataset_sha256": source_hash})
    _json(record_path, record)
    return record


def _all_records(output: Path) -> list[dict[str, Any]]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(output.glob("**/record.json"))]


def _write_reports(output: Path, records: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for row in records:
        grouped.setdefault((row["method"], row["requested_budget"], row["variant"]["name"]), []).append(row)
    aggregates: dict[str, Any] = {}
    for (method, budget, variant), rows in grouped.items():
        if len(rows) != len(SEEDS):
            continue
        control = grouped.get((method, budget, "enhanced_baseline"), [])
        success = _aggregate([row["evaluation"]["success_rate"] for row in rows])
        control_mean = float(np.mean([row["evaluation"]["success_rate"] for row in control])) if len(control) == len(SEEDS) else None
        aggregates[f"{method}/{budget}/{variant}"] = {
            "success_rate": success,
            "collision_rate": _aggregate([row["evaluation"]["collisions"] / row["evaluation"]["tasks"] for row in rows]),
            "validation_mse": _aggregate([row["supervised_metrics"]["validation"]["mse"] for row in rows]),
            "validation_mae": _aggregate([row["supervised_metrics"]["validation"]["mae"] for row in rows]),
            "validation_action_l2": _aggregate([row["supervised_metrics"]["validation"]["mean_action_l2"] for row in rows]),
            "median_inference_ms": _aggregate([row["evaluation"]["median_student_inference_ms"] for row in rows]),
            "p95_inference_ms": _aggregate([row["evaluation"]["p95_student_inference_ms"] for row in rows]),
            "parameter_count": int(rows[0]["parameter_count"]),
            "success_improvement_percentage_points": None if control_mean is None else 100 * (success["mean"] - control_mean),
        }
    _json(output / "summary.json", {"records": records, "aggregates": aggregates})
    fields = ["method", "labels", "seed", "variant", "success_rate", "collision_rate", "validation_mse",
              "validation_mae", "validation_action_l2", "median_inference_ms", "p95_inference_ms", "parameter_count"]
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in records:
            evaluation, supervised = row["evaluation"], row["supervised_metrics"]["validation"]
            writer.writerow({"method": row["method"], "labels": row["requested_budget"], "seed": row["seed"],
                             "variant": row["variant"]["name"], "success_rate": evaluation["success_rate"],
                             "collision_rate": evaluation["collisions"] / evaluation["tasks"],
                             "validation_mse": supervised["mse"], "validation_mae": supervised["mae"],
                             "validation_action_l2": supervised["mean_action_l2"],
                             "median_inference_ms": evaluation["median_student_inference_ms"],
                             "p95_inference_ms": evaluation["p95_student_inference_ms"],
                             "parameter_count": row["parameter_count"]})
    names = {"enhanced_baseline": "Enhanced baseline", "larger_mlp": "Larger MLP",
             "huber_delta_0_2": "Huber", "observation_history": "Observation history"}
    methods = sorted({row["method"] for row in records})
    budgets = sorted({row["requested_budget"] for row in records})
    lines = ["# Student Learnability Ablation", "", "Validation-only results on the frozen 30-task manifest.", "",
             "## Aggregate success", "", "| Method | Labels | Enhanced baseline | Larger MLP | Huber | Observation history |",
             "|---|---:|---:|---:|---:|---:|"]
    for method in methods:
        for budget in budgets:
            values = [aggregates.get(f"{method}/{budget}/{variant}", {}).get("success_rate", {}).get("mean") for variant in VARIANTS]
            lines.append(f"| {method} | {budget:,} | " + " | ".join("—" if value is None else f"{value:.1%}" for value in values) + " |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    groups = [(method, budget) for method in methods for budget in budgets if all(f"{method}/{budget}/{variant}" in aggregates for variant in VARIANTS)]
    if groups:
        figure, axis = plt.subplots(figsize=(10, 4.5))
        positions, width = np.arange(len(groups)), 0.2
        for index, variant in enumerate(VARIANTS):
            axis.bar(positions + (index - 1.5) * width,
                     [aggregates[f"{method}/{budget}/{variant}"]["success_rate"]["mean"] for method, budget in groups],
                     width, label=names[variant])
        axis.set(title="Validation success by student variant", xlabel="Imitation method / requested labels",
                 ylabel="Mean success rate across three seeds", xticks=positions,
                 xticklabels=[f"{method}\n{budget // 1000}k" for method, budget in groups], ylim=(0, 1))
        axis.legend()
        figure.tight_layout()
        figure.savefig(output / "final_success_rates.png", dpi=160)
        plt.close(figure)


def run(output: Path, campaign: Path, validation_manifest: Path, *, variants: tuple[str, ...] = VARIANTS,
        methods: tuple[str, ...] = METHODS, budgets: tuple[int, ...] = BUDGETS, seeds: tuple[int, ...] = SEEDS,
        dataset_profile: str = "bc_dagger") -> None:
    validation_tasks = read_manifest(validation_manifest)
    if not all(task.task_id.startswith("validation-") for task in validation_tasks):
        raise ValueError("requires frozen validation manifest")
    validation_hash = _sha256(validation_manifest)
    _json(output / "manifest.json", {"campaign": str(campaign), "methods": methods, "budgets": budgets,
                                     "seeds": seeds, "variants": variants, "dataset_profile": dataset_profile,
                                     "validation_manifest_sha256": validation_hash, "no_data_collection": True})
    for method in methods:
        for budget in budgets:
            for seed in seeds:
                path = resolve_dataset_path(campaign, method, budget, seed, profile=dataset_profile)
                for name in variants:
                    record = run_one(output=output, dataset_path=path, variant=VARIANT_CONFIGS[name], method=method,
                                     budget=budget, seed=seed, validation_tasks=validation_tasks, validation_hash=validation_hash)
                    print(method, budget, seed, name, record["evaluation"]["success_rate"], flush=True)
                    _write_reports(output, _all_records(output))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/student_learnability_ablation"))
    parser.add_argument("--campaign", type=Path, default=Path("runs/scaled_campaign/main"))
    parser.add_argument("--validation-manifest", type=Path, default=Path("manifests/validation.json"))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=METHODS)
    parser.add_argument("--budgets", nargs="+", type=int, choices=SUPPORTED_BUDGETS, default=BUDGETS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--dataset-profile", choices=("bc_dagger", "selected_plato"), default="bc_dagger")
    args = parser.parse_args()
    run(args.output, args.campaign, args.validation_manifest, variants=tuple(args.variants), methods=tuple(args.methods),
        budgets=tuple(args.budgets), seeds=tuple(args.seeds), dataset_profile=args.dataset_profile)


if __name__ == "__main__":
    main()
