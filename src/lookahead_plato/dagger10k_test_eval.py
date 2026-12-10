"""One-time held-out evaluation of the 12 frozen DAgger-10k ablation policies."""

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
VARIANTS = ("enhanced_baseline", "larger_mlp", "huber_delta_0_2", "observation_history")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def _source_paths(root: Path, seed: int, variant: str) -> tuple[Path, Path]:
    base = root / "dagger" / "requested_10000" / f"seed_{seed}" / variant
    return base / "policy.npz", base / "record.json"


def _parity_successes(episodes: list[dict[str, Any]], parity: int) -> int:
    return sum(
        bool(episode["success"])
        for episode in episodes
        if int(str(episode["task_id"]).rsplit("-", 1)[1]) % 2 == parity
    )


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rates = np.asarray([row["successes"] / 50.0 for row in rows], dtype=float)
    return {
        "per_seed_successes": [row["successes"] for row in rows],
        "success_rate_mean": float(rates.mean()),
        "success_rate_sample_std": float(rates.std(ddof=1)),
        "mean_collisions": float(np.mean([row["collisions"] for row in rows])),
        "mean_boundaries": float(np.mean([row["boundaries"] for row in rows])),
        "mean_timeouts": float(np.mean([row["timeouts"] for row in rows])),
        "even_successes_per_seed": [row["even_successes"] for row in rows],
        "odd_successes_per_seed": [row["odd_successes"] for row in rows],
        "mean_even_successes": float(np.mean([row["even_successes"] for row in rows])),
        "mean_odd_successes": float(np.mean([row["odd_successes"] for row in rows])),
    }


def run(
    source_root: Path = Path("runs/student_learnability_ablation/main"),
    output: Path = Path("results/test_eval_dagger10k"),
    test_manifest: Path = Path("manifests/test.json"),
) -> dict[str, Any]:
    tasks = read_manifest(test_manifest)
    if len(tasks) != 50 or not all(task.task_id.startswith("test-") for task in tasks):
        raise ValueError("expected exactly the held-out 50-task test manifest")
    test_hash = _sha256(test_manifest)
    manifest: dict[str, Any] = {
        "code_revision": _revision(),
        "source_root": str(source_root),
        "test_manifest_path": str(test_manifest),
        "test_manifest_sha256": test_hash,
        "method": "dagger",
        "requested_budget": 10_000,
        "seeds": SEEDS,
        "variants": VARIANTS,
        "evaluation_random_stream": "seed * 1_000",
        "diagnostic_expert": False,
        "policies": [],
    }
    rows: list[dict[str, Any]] = []
    physics = QuadrotorParams()
    for seed in SEEDS:
        for variant in VARIANTS:
            policy_path, source_record_path = _source_paths(source_root, seed, variant)
            source_record = _read(source_record_path)
            policy_hash = _sha256(policy_path)
            validation_hash = _sha256(source_record_path)
            target = output / f"seed_{seed}" / variant / "record.json"
            manifest["policies"].append({
                "seed": seed, "variant": variant, "policy_path": str(policy_path),
                "policy_sha256": policy_hash, "validation_record_path": str(source_record_path),
                "validation_record_sha256": validation_hash,
            })
            if target.exists():
                row = _read(target)
                expected = {
                    "seed": seed, "variant": variant, "test_manifest_sha256": test_hash,
                    "checkpoint_sha256": policy_hash,
                }
                if all(row.get(key) == value for key, value in expected.items()):
                    rows.append(row)
                    continue
                raise ValueError(f"existing test result is incompatible: {target}")

            policy, metadata = load_policy_checkpoint(policy_path)
            history_steps = int(source_record["variant"]["history_steps"])
            evaluation, raw_episodes = evaluate_student(
                policy, tasks, physics=physics, controller_config=PILOT_CONFIG,
                seed=seed * 1_000, diagnostic_expert=False, history_steps=history_steps,
            )
            episodes = [
                {
                    "task_id": episode["task_id"],
                    "success": episode["success"],
                    "collision": episode["collision"],
                    "boundary": episode["boundary"],
                    "timeout": episode["timeout"],
                }
                for episode in raw_episodes
            ]
            row = {
                "method": "dagger",
                "requested_budget": 10_000,
                "seed": seed,
                "variant": variant,
                "history_steps": history_steps,
                "successes": evaluation["successes"],
                "collisions": evaluation["collisions"],
                "boundaries": evaluation["boundaries"],
                "timeouts": evaluation["timeouts"],
                "even_successes": _parity_successes(episodes, 0),
                "odd_successes": _parity_successes(episodes, 1),
                "episodes": episodes,
                "test_manifest_sha256": test_hash,
                "checkpoint_path": str(policy_path),
                "checkpoint_sha256": policy_hash,
                "checkpoint_metadata": metadata,
                "validation_record_path": str(source_record_path),
                "validation_record_sha256": validation_hash,
                "evaluation_seed": seed * 1_000,
                "diagnostic_expert": False,
            }
            _write(target, row)
            rows.append(row)
    result = {
        "manifest": manifest,
        "records": rows,
        "aggregates": {
            variant: _aggregate([row for row in rows if row["variant"] == variant])
            for variant in VARIANTS
        },
    }
    _write(output / "test_dagger10k_results.json", result)
    return result


def print_summary(result: dict[str, Any]) -> None:
    print("variant,per_seed_successes,mean_success_pct,sd_success_pct,collisions,boundaries,even_successes,odd_successes")
    for variant, row in result["aggregates"].items():
        print(
            f"{variant},{'|'.join(map(str, row['per_seed_successes']))},"
            f"{100.0 * row['success_rate_mean']:.1f},{100.0 * row['success_rate_sample_std']:.1f},"
            f"{row['mean_collisions']:.2f},{row['mean_boundaries']:.2f},"
            f"{row['mean_even_successes']:.2f},{row['mean_odd_successes']:.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path("runs/student_learnability_ablation/main"))
    parser.add_argument("--output", type=Path, default=Path("results/test_eval_dagger10k"))
    parser.add_argument("--test-manifest", type=Path, default=Path("manifests/test.json"))
    args = parser.parse_args()
    print_summary(run(args.source_root, args.output, args.test_manifest))


if __name__ == "__main__":
    main()
