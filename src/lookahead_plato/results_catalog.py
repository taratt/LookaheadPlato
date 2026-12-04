"""Create one provenance-preserving catalog of all collected experiment results."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


OMITTED_RAW_FIELDS = {
    "episodes",
    "state_trace",
    "action_trace",
    "best_states",
    "best_normalized_actions",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compact(value: Any) -> Any:
    """Retain measured metrics/configuration while dropping redundant raw traces."""
    if isinstance(value, dict):
        return {key: _compact(item) for key, item in value.items() if key not in OMITTED_RAW_FIELDS}
    if isinstance(value, list):
        return [_compact(item) for item in value]
    return value


def build_catalog(runs_root: Path, output: Path) -> dict[str, Any]:
    artifacts = []
    for path in sorted(runs_root.rglob("*.json")):
        if path.resolve() == output.resolve():
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            artifacts.append({
                "source_path": str(path.relative_to(runs_root)),
                "sha256": _sha256(path),
                "parse_error": str(error),
            })
            continue
        artifacts.append({
            "source_path": str(path.relative_to(runs_root)),
            "sha256": _sha256(path),
            "document": _compact(document),
        })
    catalog = {
        "schema_version": 1,
        "scope": {
            "runs_root": str(runs_root),
            "held_out_test_accessed": False,
            "included_artifacts": len(artifacts),
            "omitted_raw_fields": sorted(OMITTED_RAW_FIELDS),
            "note": "All JSON experiment artifacts are inlined. Raw rollout trajectories are omitted because they are redundant with the recorded aggregate and per-episode metrics.",
        },
        "artifacts": artifacts,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(catalog, indent=2, sort_keys=True), encoding="utf-8")
    return catalog


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("runs/project_results_catalog.json"))
    args = parser.parse_args()
    catalog = build_catalog(args.runs_root, args.output)
    print(json.dumps({"output": str(args.output), "artifacts": catalog["scope"]["included_artifacts"]}))


if __name__ == "__main__":
    main()
