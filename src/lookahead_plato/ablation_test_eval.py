"""One-time held-out evaluation of frozen P4 student-ablation policies."""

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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def _sources(root: Path) -> list[tuple[Path, Path, dict[str, Any]]]:
    """Discover every final ablation policy, intentionally excluding smoke output."""
    sources = []
    for policy_path in sorted(root.glob("**/policy.npz")):
        if "smoke" in policy_path.parts:
            continue
        record_path = policy_path.with_name("record.json")
        if not record_path.exists():
            raise FileNotFoundError(f"missing validation record for {policy_path}")
        record = _read(record_path)
        required = {"method", "requested_budget", "seed", "variant", "evaluation", "episodes"}
        if not required.issubset(record):
            raise ValueError(f"not an ablation-policy record: {record_path}")
        sources.append((policy_path, record_path, record))
    if not sources:
        raise FileNotFoundError(f"no ablation policies found under {root}")
    return sources


def _parity(episodes: list[dict[str, Any]], parity: int) -> list[dict[str, Any]]:
    return [episode for episode in episodes if int(str(episode["task_id"]).rsplit("-", 1)[1]) % 2 == parity]


def _success_rate(episodes: list[dict[str, Any]]) -> float:
    return float(np.mean([bool(episode["success"]) for episode in episodes]))


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rates = np.asarray([row["evaluation"]["success_rate"] for row in rows], dtype=float)
    l2_values = [row["evaluation"]["mean_on_policy_imitation_l2"] for row in rows]
    return {
        "per_seed_successes": [int(row["evaluation"]["successes"]) for row in rows],
        "success_rate_mean": float(rates.mean()),
        "success_rate_sample_std": float(rates.std(ddof=1)) if len(rates) > 1 else 0.0,
        "success_rate_standard_error": float(rates.std(ddof=1) / sqrt(len(rates))) if len(rates) > 1 else 0.0,
        "mean_collisions": float(np.mean([row["evaluation"]["collisions"] for row in rows])),
        "mean_boundaries": float(np.mean([row["evaluation"]["boundaries"] for row in rows])),
        "mean_timeouts": float(np.mean([row["evaluation"]["timeouts"] for row in rows])),
        "mean_on_policy_imitation_l2": None if any(value is None for value in l2_values) else float(np.mean(l2_values)),
        "even_task_success_rate_per_seed": [row["parity_success_rates"]["even"] for row in rows],
        "odd_task_success_rate_per_seed": [row["parity_success_rates"]["odd"] for row in rows],
        "even_task_success_rate_mean": float(np.mean([row["parity_success_rates"]["even"] for row in rows])),
        "odd_task_success_rate_mean": float(np.mean([row["parity_success_rates"]["odd"] for row in rows])),
    }


def run(
    source_root: Path = Path("runs/student_learnability_ablation"),
    output: Path = Path("results/test_eval_ablation"),
    test_manifest: Path = Path("manifests/test.json"),
) -> dict[str, Any]:
    """Evaluate immutable ablation checkpoints, without diagnostics or training."""
    tasks = read_manifest(test_manifest)
    if len(tasks) != 50 or not all(task.task_id.startswith("test-") for task in tasks):
        raise ValueError("expected the held-out 50-task test manifest")
    test_hash = _sha256(test_manifest)
    sources = _sources(source_root)
    manifest: dict[str, Any] = {
        "code_revision": _revision(),
        "source_root": str(source_root),
        "test_manifest_path": str(test_manifest),
        "test_manifest_sha256": test_hash,
        "evaluation_random_stream": "seed * 1_000",
        "diagnostic_expert": False,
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
        "policies": [],
    }
    rows: list[dict[str, Any]] = []
    physics = QuadrotorParams()
    for policy_path, validation_record_path, source_record in sources:
        method = str(source_record["method"])
        budget = int(source_record["requested_budget"])
        seed = int(source_record["seed"])
        variant = str(source_record["variant"]["name"])
        target = output / method / f"requested_{budget}" / f"seed_{seed}" / variant / "record.json"
        policy_hash, validation_hash = _sha256(policy_path), _sha256(validation_record_path)
        manifest["policies"].append({
            "method": method,
            "requested_budget": budget,
            "seed": seed,
            "variant": variant,
            "policy_path": str(policy_path),
            "policy_sha256": policy_hash,
            "validation_record_path": str(validation_record_path),
            "validation_record_sha256": validation_hash,
        })
        if target.exists():
            record = _read(target)
            expected = {
                "method": method,
                "requested_budget": budget,
                "seed": seed,
                "test_manifest_sha256": test_hash,
                "checkpoint_sha256": policy_hash,
            }
            if all(record.get(key) == value for key, value in expected.items()):
                rows.append(record)
                continue
            raise ValueError(f"existing test result is incompatible: {target}")

        policy, metadata = load_policy_checkpoint(policy_path)
        history_steps = int(source_record["variant"].get("history_steps", 1))
        evaluation, episodes = evaluate_student(
            policy, tasks, physics=physics, controller_config=PILOT_CONFIG,
            seed=seed * 1_000, diagnostic_expert=False, history_steps=history_steps,
        )
        even, odd = _parity(episodes, 0), _parity(episodes, 1)
        record = {
            # Preserve the validation record schema; replace only test-dependent results.
            **source_record,
            "evaluation": evaluation,
            "episodes": episodes,
            "test_manifest_sha256": test_hash,
            "checkpoint_sha256": policy_hash,
            "checkpoint_path": str(policy_path),
            "checkpoint_metadata": metadata,
            "evaluation_seed": seed * 1_000,
            "diagnostic_expert": False,
            "parity_success_rates": {
                "even": _success_rate(even),
                "odd": _success_rate(odd),
                "even_tasks": len(even),
                "odd_tasks": len(odd),
            },
        }
        _write(target, record)
        rows.append(record)

    result = {"manifest": manifest, "records": rows, "aggregates": {}}
    groups: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["method"], row["requested_budget"], row["variant"]["name"]), []).append(row)
    for (method, budget, variant), group in sorted(groups.items()):
        result["aggregates"][f"{method}/{budget}/{variant}"] = _aggregate(group)
    _write(output / "test_ablation_results.json", result)
    return result


def print_summary(result: dict[str, Any]) -> None:
    print(
        "method,budget,variant,per_seed_successes,mean_success_pct,sd_success_pct,"
        "collisions,boundaries,timeouts,on_policy_l2,even_success_pct,odd_success_pct"
    )
    for key, values in result["aggregates"].items():
        method, budget, variant = key.split("/", 2)
        successes = "|".join(str(value) for value in values["per_seed_successes"])
        l2 = "N/A" if values["mean_on_policy_imitation_l2"] is None else f"{values['mean_on_policy_imitation_l2']:.4f}"
        print(
            f"{method},{budget},{variant},{successes},"
            f"{100.0 * values['success_rate_mean']:.1f},{100.0 * values['success_rate_sample_std']:.1f},"
            f"{values['mean_collisions']:.2f},{values['mean_boundaries']:.2f},{values['mean_timeouts']:.2f},"
            f"{l2},{100.0 * values['even_task_success_rate_mean']:.1f},"
            f"{100.0 * values['odd_task_success_rate_mean']:.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path("runs/student_learnability_ablation"))
    parser.add_argument("--output", type=Path, default=Path("results/test_eval_ablation"))
    parser.add_argument("--test-manifest", type=Path, default=Path("manifests/test.json"))
    args = parser.parse_args()
    print_summary(run(args.source_root, args.output, args.test_manifest))


if __name__ == "__main__":
    main()
