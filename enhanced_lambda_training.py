"""Meaningful-budget enhanced-student lambda shortlist and matched-L comparison."""

from __future__ import annotations

import json
import argparse
from pathlib import Path

from lookahead_plato.campaign import run_scaled_validation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/enhanced_campaign/lambda_training"))
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=(1_000, 5_000),
        choices=(1_000, 5_000),
        help="Requested label budgets, in execution priority order.",
    )
    args = parser.parse_args()
    output = args.output
    # Teacher-shortlisted configurations plus the two shared values needed to
    # isolate L=1 versus L=5 at equal agreement strength.
    candidates = {
        "plato_l1": (10.0, 100.0),
        "lookahead_l5": (10.0, 30.0, 100.0, 300.0),
    }
    results = {}
    for method, values in candidates.items():
        for value in values:
            run_output = output / f"{method}_lambda_{value:g}"
            summary = run_scaled_validation(
                run_output, Path("manifests/train.json"), Path("manifests/validation.json"),
                {"plato_l1": value if method == "plato_l1" else 100.0,
                 "lookahead_l5": value if method == "lookahead_l5" else 10.0},
                methods=(method,), student_variant="enhanced", budgets=tuple(args.budgets),
            )
            results[f"{method}/{value:g}"] = summary["aggregates"][f"{method}/{max(args.budgets)}"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "shortlist_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
