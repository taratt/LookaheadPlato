"""Aggregate enhanced teacher-sweep results and select validation shortlists."""

from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path

import numpy as np


def stats(values: list[float]) -> dict[str, object]:
    values_array = np.asarray(values, dtype=float)
    return {
        "individual": values,
        "mean": float(values_array.mean()),
        "sample_std": float(values_array.std(ddof=1)) if len(values_array) > 1 else 0.0,
        "standard_error": float(values_array.std(ddof=1) / sqrt(len(values_array))) if len(values_array) > 1 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.input.read_text(encoding="utf-8"))
    aggregate: dict[str, dict[float, dict[str, object]]] = {}
    for method in ("plato_l1", "lookahead_l5"):
        aggregate[method] = {}
        for value in raw["lambdas"]:
            rows = [raw["results"][f"{seed}/{method}/{value:g}"] for seed in raw["seeds"]]
            aggregate[method][value] = {
                "success_rate": stats([row["success_rate"] for row in rows]),
                "collisions": stats([row["collisions"] for row in rows]),
                "mean_minimum_clearance": stats([row["mean_minimum_clearance"] for row in rows]),
                "mean_task_cost": stats([row["mean_task_cost"] for row in rows]),
                "mean_agreement_mse": stats([row["mean_agreement_mse"] for row in rows]),
                "median_teacher_planning_ms": stats([row["median_teacher_planning_ms"] for row in rows]),
            }
    # Prespecified lexicographic ranking: reliable completion, then safety,
    # then clearance and nominal task objective. Agreement is reported rather
    # than optimized directly to avoid selecting a teacher that ignores task cost.
    ranking: dict[str, list[float]] = {}
    for method, rows in aggregate.items():
        ranking[method] = sorted(
            rows,
            key=lambda value: (
                -rows[value]["success_rate"]["mean"],
                rows[value]["collisions"]["mean"],
                -rows[value]["mean_minimum_clearance"]["mean"],
                rows[value]["mean_task_cost"]["mean"],
            ),
        )
    # Compare the two shared values required by the study, plus the best
    # teacher-only choice for each horizon in subsequent student training.
    output = {
        "teacher_aggregate": aggregate,
        "ranking": ranking,
        "shortlist": {method: values[:2] for method, values in ranking.items()},
        "matched_lambdas": [10.0, 100.0],
        "selection_rule": "maximize success; minimize collisions; maximize clearance; minimize base task cost",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
