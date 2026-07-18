from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path("/home/tahiti/RIFT")

PLAN_PATH = (
    ROOT
    / "data"
    / "experiment_plan"
    / "generation_jobs.jsonl"
)

OUTPUT_ROOT = ROOT / "outputs" / "generations"

MODELS = [
    "qwen3_8b",
    "mistral_7b",
    "gemma3_12b",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []

    if not path.is_file():
        return rows

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()

            if not line:
                continue

            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue

            if isinstance(value, dict):
                rows.append(value)

    return rows


jobs = read_jsonl(PLAN_PATH)

planned_by_experiment: Counter[str] = Counter()

for row in jobs:
    planned_by_experiment[
        str(row.get("experiment", ""))
    ] += int(row.get("planned_calls", 0))

planned_total = sum(planned_by_experiment.values())

print("RIFT GENERATION STATUS")
print("=" * 96)

grand_completed = 0

for model in MODELS:
    calls_path = (
        OUTPUT_ROOT
        / model
        / "calls.jsonl"
    )

    failure_path = (
        OUTPUT_ROOT
        / model
        / "failures.jsonl"
    )

    rows = read_jsonl(calls_path)
    failures = read_jsonl(failure_path)

    unique = {
        str(row.get("call_id")): row
        for row in rows
        if row.get("call_id")
    }

    completed_by_experiment = Counter(
        str(row.get("experiment", ""))
        for row in unique.values()
    )

    grand_completed += len(unique)

    print()
    print(
        f"{model}: "
        f"{len(unique)}/{planned_total} "
        f"remaining={max(0, planned_total-len(unique))} "
        f"failure_log_rows={len(failures)}"
    )

    for experiment in (
        "main",
        "stochastic",
        "third_round",
        "no_critique",
        "alternative_prompt",
    ):
        print(
            f"  {experiment:20s} "
            f"{completed_by_experiment[experiment]:5d}/"
            f"{planned_by_experiment[experiment]:5d}"
        )

print()
print("=" * 96)
print(
    f"ALL MODELS: {grand_completed}/"
    f"{planned_total * len(MODELS)}"
)
print(
    f"REMAINING:  "
    f"{max(0, planned_total * len(MODELS) - grand_completed)}"
)
