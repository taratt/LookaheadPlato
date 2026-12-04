"""Validation-only follow-up analyses for completed scaled campaigns."""

from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path
from typing import Any

import numpy as np

from .physics import QuadrotorParams
from .tasks import read_manifest


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _stats(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    return {
        "individual": values,
        "mean": float(array.mean()),
        "sample_std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "standard_error": float(array.std(ddof=1) / sqrt(len(array))) if len(array) > 1 else 0.0,
    }


def _episode_metrics(episode: dict[str, Any], task: Any, physics: QuadrotorParams) -> dict[str, float | bool]:
    states = np.asarray(episode["state_trace"], dtype=float)
    positions = states[:, (0, 2)]
    goal_distance = np.linalg.norm(positions - np.asarray(task.goal), axis=1)
    clearances = []
    for circle in task.obstacles:
        clearances.append(np.linalg.norm(positions - np.asarray((circle.x, circle.z)), axis=1) - circle.radius - physics.body_radius)
    minimum_clearance = float(np.min(np.stack(clearances))) if clearances else float("inf")
    final_speed = float(np.linalg.norm(states[-1, (1, 3)]))
    final_pitch = float(abs(states[-1, 4]))
    near_goal_unstable = bool(
        not episode["success"] and goal_distance.min() <= 0.25
        and (final_speed > 0.45 or final_pitch > 0.30)
    )
    return {
        "minimum_clearance": minimum_clearance,
        "minimum_goal_distance": float(goal_distance.min()),
        "final_goal_distance": float(goal_distance[-1]),
        "final_speed": final_speed,
        "final_abs_pitch": final_pitch,
        "near_goal_unstable": near_goal_unstable,
    }


def analyze_scaled(summary_path: Path, validation_manifest: Path) -> dict[str, Any]:
    summary = _load(summary_path)
    tasks = {task.task_id: task for task in read_manifest(validation_manifest)}
    physics = QuadrotorParams()
    failure: dict[str, Any] = {}
    safety: dict[str, Any] = {}
    for method in summary["manifest"]["methods"]:
        for budget in summary["manifest"]["requested_budgets"]:
            rows = [row for row in summary["records"] if row["method"] == method and row["requested_budget"] == budget]
            episodes = [episode for row in rows for episode in row["episodes"]]
            enriched = [_episode_metrics(episode, tasks[episode["task_id"]], physics) for episode in episodes]
            key = f"{method}/{budget}"
            failure[key] = {
                "episodes": len(episodes),
                "successes": sum(bool(episode["success"]) for episode in episodes),
                "collisions": sum(bool(episode["collision"]) for episode in episodes),
                "boundaries": sum(bool(episode["boundary"]) for episode in episodes),
                "timeouts": sum(bool(episode["timeout"]) for episode in episodes),
                "near_goal_unstable": sum(bool(item["near_goal_unstable"]) for item in enriched),
                "minimum_goal_distance": _stats([float(item["minimum_goal_distance"]) for item in enriched]),
                "final_goal_distance": _stats([float(item["final_goal_distance"]) for item in enriched]),
                "minimum_clearance": _stats([float(item["minimum_clearance"]) for item in enriched]),
                "final_speed": _stats([float(item["final_speed"]) for item in enriched]),
            }
            # Collection safety is intentionally separate from student-only deployment safety.
            collection_rows = [row["collection"] for row in rows]
            executed = sum(int(item.get("executed_steps", 0)) for item in collection_rows)
            train_collisions = sum(int(item.get("training_collisions", 0)) for item in collection_rows)
            latency = [
                float(item["median_execution_controller_ms"])
                for item in collection_rows if item.get("median_execution_controller_ms") is not None
            ]
            variations = [row["label_variability"] for row in rows if row["label_variability"] is not None]
            safety[key] = {
                "training_collision_count_recorded_rounds": train_collisions,
                "training_executed_steps_recorded_rounds": executed,
                "training_collisions_per_1000_recorded_rounds": 1000.0 * train_collisions / executed if executed else None,
                "teacher_execution_latency_ms_round_medians": _stats(latency) if latency else None,
                "label_variability_mean_rms": _stats(
                    [float(item["mean_rms_deviation"]) for item in variations]
                ) if variations else None,
                "label_variability_mean_max_pairwise_l2": _stats(
                    [float(item["mean_max_pairwise_l2"]) for item in variations]
                ) if variations else None,
            }
    return {"failure_modes": failure, "training_safety_and_label_variability": safety}


def analyze_lambda_sweep(sweep_path: Path) -> dict[str, Any]:
    sweep = _load(sweep_path)
    output: dict[str, Any] = {"selected": sweep["lambdas"], "methods": {}}
    for method, result in sweep["results"].items():
        rows = []
        for row in result["rows"]:
            final = row["final"]
            rows.append({
                "lambda": row["lambda"],
                "actual_labels": final["labels"],
                "success_rate": final["evaluation"]["success_rate"],
                "collisions": final["evaluation"]["collisions"],
                "action_l2": final["evaluation"]["mean_on_policy_imitation_l2"],
            })
        output["methods"][method] = {
            "candidates": rows,
            "selected": result["selected"]["lambda"],
            "confirmation_seed_43": {
                "actual_labels": result["confirmation_seed_43"]["labels"],
                "success_rate": result["confirmation_seed_43"]["evaluation"]["success_rate"],
                "collisions": result["confirmation_seed_43"]["evaluation"]["collisions"],
                "action_l2": result["confirmation_seed_43"]["evaluation"]["mean_on_policy_imitation_l2"],
            },
        }
    # These four candidate records are the requested limited shared-lambda comparison.
    output["matched_lambda_comparison"] = {
        str(value): {
            method: next(row for row in output["methods"][method]["candidates"] if row["lambda"] == value)
            for method in ("plato_l1", "lookahead_l5")
        }
        for value in (10.0, 100.0)
    }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, default=Path("manifests/validation.json"))
    parser.add_argument("--lambda-sweep", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "scaled_validation_followup": analyze_scaled(args.summary, args.validation_manifest),
        "lambda_sweep_followup": analyze_lambda_sweep(args.lambda_sweep),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
