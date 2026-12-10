"""One-time held-out evaluation of frozen matched-horizon checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
from typing import Any

import numpy as np

from .campaign import _revision
from .physics import QuadrotorParams
from .policy import load_policy_checkpoint
from .tasks import read_manifest
from .train import PILOT_CONFIG, evaluate_student


SEEDS = (42, 43, 44)
ARMS = ("no_agreement", "plato_l1", "lookahead_l5")
BUDGETS = (5_000, 10_000)
ROUND_INDICES = {5_000: 1, 10_000: 2}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def _paths(checkpoint_root: Path, output: Path, seed: int, arm: str, budget: int) -> tuple[Path, Path, Path]:
    source = checkpoint_root / f"seed_{seed}" / arm / f"requested_{budget}"
    target = output / f"seed_{seed}" / arm / f"requested_{budget}"
    return source / "policy.npz", source / "record.json", target / "record.json"


def _episode_subset(episodes: list[dict[str, Any]], parity: int) -> list[dict[str, Any]]:
    return [row for row in episodes if int(str(row["task_id"]).rsplit("-", 1)[1]) % 2 == parity]


def _rate(rows: list[dict[str, Any]]) -> float:
    return float(np.mean([bool(row["success"]) for row in rows]))


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    success_rates = [float(row["evaluation"]["success_rate"]) for row in rows]
    return {
        "per_seed_successes": [int(row["evaluation"]["successes"]) for row in rows],
        "success_rate_mean": float(np.mean(success_rates)),
        "success_rate_sample_std": float(np.std(success_rates, ddof=1)) if len(rows) > 1 else 0.0,
        "success_rate_standard_error": float(np.std(success_rates, ddof=1) / sqrt(len(rows))) if len(rows) > 1 else 0.0,
        "mean_collisions": float(np.mean([row["evaluation"]["collisions"] for row in rows])),
        "mean_boundaries": float(np.mean([row["evaluation"]["boundaries"] for row in rows])),
        "mean_timeouts": float(np.mean([row["evaluation"]["timeouts"] for row in rows])),
        "mean_on_policy_imitation_l2": float(np.mean([row["evaluation"]["mean_on_policy_imitation_l2"] for row in rows])),
        "even_task_success_rate_per_seed": [row["parity_success_rates"]["even"] for row in rows],
        "odd_task_success_rate_per_seed": [row["parity_success_rates"]["odd"] for row in rows],
        "even_task_success_rate_mean": float(np.mean([row["parity_success_rates"]["even"] for row in rows])),
        "odd_task_success_rate_mean": float(np.mean([row["parity_success_rates"]["odd"] for row in rows])),
    }


def run(
    checkpoint_root: Path = Path("results/matched_horizon"),
    output: Path = Path("results/test_eval"),
    test_manifest: Path = Path("manifests/test.json"),
) -> dict[str, Any]:
    """Evaluate the 18 immutable P2 policies without modifying them."""
    tasks = read_manifest(test_manifest)
    if len(tasks) != 50 or not all(task.task_id.startswith("test-") for task in tasks):
        raise ValueError("expected exactly the held-out 50-task test manifest")
    test_hash = _sha256(test_manifest)
    output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "code_revision": _revision(),
        "test_manifest_path": str(test_manifest),
        "test_manifest_sha256": test_hash,
        "checkpoint_root": str(checkpoint_root),
        "seeds": SEEDS,
        "arms": ARMS,
        "budgets": BUDGETS,
        "evaluation_random_stream": "seed * 10_000 + round_index",
        "round_indices": ROUND_INDICES,
        "mppi": {
            "horizon": PILOT_CONFIG.horizon,
            "samples": PILOT_CONFIG.samples,
            "optimization_iterations": PILOT_CONFIG.optimization_iterations,
            "temperature": PILOT_CONFIG.temperature,
            "noise_std": PILOT_CONFIG.noise_std,
            "goal_weight": PILOT_CONFIG.goal_weight,
            "terminal_goal_weight": PILOT_CONFIG.terminal_goal_weight,
            "velocity_weight": PILOT_CONFIG.velocity_weight,
            "pitch_weight": PILOT_CONFIG.pitch_weight,
            "control_weight": PILOT_CONFIG.control_weight,
            "obstacle_margin": PILOT_CONFIG.obstacle_margin,
            "obstacle_weight": PILOT_CONFIG.obstacle_weight,
            "collision_weight": PILOT_CONFIG.collision_weight,
        },
        "checkpoints": [],
    }
    rows: list[dict[str, Any]] = []
    physics = QuadrotorParams()
    for seed in SEEDS:
        for arm in ARMS:
            for budget in BUDGETS:
                policy_path, source_record_path, record_path = _paths(checkpoint_root, output, seed, arm, budget)
                checkpoint_hash = _sha256(policy_path)
                manifest["checkpoints"].append({
                    "seed": seed,
                    "arm": arm,
                    "requested_budget": budget,
                    "policy_path": str(policy_path),
                    "policy_sha256": checkpoint_hash,
                    "validation_record_path": str(source_record_path),
                    "validation_record_sha256": _sha256(source_record_path),
                })
                if record_path.exists():
                    record = _json(record_path)
                    expected = {
                        "seed": seed, "arm": arm, "requested_budget": budget,
                        "test_manifest_sha256": test_hash, "checkpoint_sha256": checkpoint_hash,
                    }
                    if all(record.get(key) == value for key, value in expected.items()):
                        rows.append(record)
                        continue
                    raise ValueError(f"existing test result is incompatible: {record_path}")

                policy, metadata = load_policy_checkpoint(policy_path)
                source_record = _json(source_record_path)
                evaluation_seed = seed * 10_000 + ROUND_INDICES[budget]
                evaluation, episodes = evaluate_student(
                    policy, tasks, physics=physics, controller_config=PILOT_CONFIG,
                    seed=evaluation_seed, diagnostic_expert=True,
                )
                even, odd = _episode_subset(episodes, 0), _episode_subset(episodes, 1)
                record = {
                    # Retain the matched-horizon record schema and add test-evaluation provenance.
                    **source_record,
                    "evaluation": evaluation,
                    "episodes": episodes,
                    "test_manifest_sha256": test_hash,
                    "checkpoint_sha256": checkpoint_hash,
                    "checkpoint_path": str(policy_path),
                    "checkpoint_metadata": metadata,
                    "evaluation_seed": evaluation_seed,
                    "parity_success_rates": {
                        "even": _rate(even),
                        "odd": _rate(odd),
                        "even_tasks": len(even),
                        "odd_tasks": len(odd),
                    },
                }
                _write(record_path, record)
                rows.append(record)
    result = {"manifest": manifest, "records": rows, "aggregates": {}}
    for arm in ARMS:
        for budget in BUDGETS:
            subset = [row for row in rows if row["arm"] == arm and row["requested_budget"] == budget]
            result["aggregates"][f"{arm}/{budget}"] = _aggregate(subset)
    _write(output / "test_results.json", result)
    return result


def print_summary(result: dict[str, Any]) -> None:
    print(
        "arm,budget,per_seed_successes,mean_success_pct,sd_success_pct,"
        "collisions,boundary_exits,timeouts,on_policy_l2,even_success_pct,odd_success_pct"
    )
    for arm in ARMS:
        for budget in BUDGETS:
            row = result["aggregates"][f"{arm}/{budget}"]
            successes = "|".join(str(value) for value in row["per_seed_successes"])
            print(
                f"{arm},{budget},{successes},"
                f"{100.0 * row['success_rate_mean']:.1f},{100.0 * row['success_rate_sample_std']:.1f},"
                f"{row['mean_collisions']:.2f},{row['mean_boundaries']:.2f},{row['mean_timeouts']:.2f},"
                f"{row['mean_on_policy_imitation_l2']:.4f},"
                f"{100.0 * row['even_task_success_rate_mean']:.1f},"
                f"{100.0 * row['odd_task_success_rate_mean']:.1f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, default=Path("results/matched_horizon"))
    parser.add_argument("--output", type=Path, default=Path("results/test_eval"))
    parser.add_argument("--test-manifest", type=Path, default=Path("manifests/test.json"))
    args = parser.parse_args()
    print_summary(run(args.checkpoint_root, args.output, args.test_manifest))


if __name__ == "__main__":
    main()
