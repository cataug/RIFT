from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path("/home/tahiti/RIFT")

MANIFEST_PATH = (
    ROOT
    / "data"
    / "manifests"
    / "rift_eval_2238.jsonl"
)

PLAN_DIR = ROOT / "data" / "experiment_plan"
PLAN_DIR.mkdir(parents=True, exist_ok=True)

AUX_PATH = PLAN_DIR / "auxiliary_subset_460.jsonl"
JOBS_PATH = PLAN_DIR / "generation_jobs.jsonl"
SUMMARY_PATH = PLAN_DIR / "generation_plan_summary.csv"
AUDIT_PATH = PLAN_DIR / "generation_plan_audit.txt"

SEED = 42


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSONL: {path}, line {line_no}: {exc}"
                ) from exc

            if not isinstance(value, dict):
                raise RuntimeError(
                    f"Expected JSON object: {path}, line {line_no}"
                )

            rows.append(value)

    return rows


def write_jsonl(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )


def label_of(row: dict[str, Any]) -> int:
    value = row.get("label_hallucination", 0)

    if isinstance(value, bool):
        return int(value)

    try:
        return int(value)
    except (TypeError, ValueError):
        text = str(value).strip().lower()

        if text in {"1", "yes", "true", "hallucinated"}:
            return 1

        return 0


def stable_shuffle(
    rows: list[dict[str, Any]],
    seed_name: str,
) -> list[dict[str, Any]]:
    copied = list(rows)
    rng = random.Random(f"{SEED}-{seed_name}")
    rng.shuffle(copied)
    return copied


def balanced_binary_pick(
    rows: list[dict[str, Any]],
    target: int,
    seed_name: str,
) -> list[dict[str, Any]]:
    if target <= 0:
        return []

    by_label: dict[int, list[dict[str, Any]]] = {
        0: [],
        1: [],
    }

    for row in rows:
        by_label[label_of(row)].append(row)

    by_label[0] = stable_shuffle(
        by_label[0],
        f"{seed_name}-label-0",
    )
    by_label[1] = stable_shuffle(
        by_label[1],
        f"{seed_name}-label-1",
    )

    target_0 = target // 2
    target_1 = target - target_0

    selected = (
        by_label[0][:target_0]
        + by_label[1][:target_1]
    )

    selected_ids = {
        str(row["example_id"])
        for row in selected
    }

    if len(selected) < target:
        leftovers = [
            row
            for label in (0, 1)
            for row in by_label[label]
            if str(row["example_id"]) not in selected_ids
        ]

        leftovers = stable_shuffle(
            leftovers,
            f"{seed_name}-fallback",
        )

        selected.extend(
            leftovers[: target - len(selected)]
        )

    if len(selected) != target:
        raise RuntimeError(
            f"{seed_name}: requested {target}, "
            f"selected {len(selected)}"
        )

    selected = stable_shuffle(
        selected,
        f"{seed_name}-final",
    )

    return selected


def allocate_evenly(
    total: int,
    keys: list[str],
) -> dict[str, int]:
    if not keys:
        return {}

    base = total // len(keys)
    remainder = total % len(keys)

    allocation: dict[str, int] = {}

    for index, key in enumerate(sorted(keys)):
        allocation[key] = base + int(index < remainder)

    return allocation


def build_auxiliary_subset(
    manifest: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []

    # ------------------------------------------------------------
    # HaluEval: 160 = 40 from each of four tasks
    # ------------------------------------------------------------
    halueval = [
        row
        for row in manifest
        if row.get("dataset") == "HaluEval"
    ]

    halueval_tasks = sorted({
        str(row.get("task", ""))
        for row in halueval
    })

    if len(halueval_tasks) != 4:
        raise RuntimeError(
            "Expected four HaluEval tasks, found: "
            + repr(halueval_tasks)
        )

    for task in halueval_tasks:
        pool = [
            row
            for row in halueval
            if str(row.get("task", "")) == task
        ]

        selected.extend(
            balanced_binary_pick(
                pool,
                target=40,
                seed_name=f"halueval-{task}",
            )
        )

    # ------------------------------------------------------------
    # RAGTruth: 150, allocated evenly across available tasks
    # ------------------------------------------------------------
    ragtruth = [
        row
        for row in manifest
        if row.get("dataset") == "RAGTruth"
    ]

    ragtruth_tasks = sorted({
        str(row.get("task", ""))
        for row in ragtruth
    })

    ragtruth_allocation = allocate_evenly(
        150,
        ragtruth_tasks,
    )

    for task in ragtruth_tasks:
        pool = [
            row
            for row in ragtruth
            if str(row.get("task", "")) == task
        ]

        selected.extend(
            balanced_binary_pick(
                pool,
                target=ragtruth_allocation[task],
                seed_name=f"ragtruth-{task}",
            )
        )

    # ------------------------------------------------------------
    # SelfCheckGPT WikiBio: 150
    # ------------------------------------------------------------
    wikibio = [
        row
        for row in manifest
        if row.get("dataset") == "SelfCheckGPT_WikiBio"
    ]

    selected.extend(
        balanced_binary_pick(
            wikibio,
            target=150,
            seed_name="wikibio",
        )
    )

    selected_ids = [
        str(row["example_id"])
        for row in selected
    ]

    if len(selected) != 460:
        raise RuntimeError(
            f"Auxiliary subset should contain 460 rows, "
            f"found {len(selected)}"
        )

    if len(set(selected_ids)) != len(selected_ids):
        raise RuntimeError(
            "Duplicate example IDs in auxiliary subset"
        )

    selected = stable_shuffle(
        selected,
        "auxiliary-subset-final",
    )

    return selected


def build_jobs(
    manifest: list[dict[str, Any]],
    auxiliary: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []

    # Main two-round trajectories.
    for row in manifest:
        example_id = str(row["example_id"])

        jobs.append({
            "job_id": f"main::{example_id}",
            "experiment": "main",
            "example_id": example_id,
            "planned_calls": 2,
        })

    # Three stochastic direct answers per auxiliary example.
    for row in auxiliary:
        example_id = str(row["example_id"])

        jobs.append({
            "job_id": f"stochastic::{example_id}",
            "experiment": "stochastic",
            "example_id": example_id,
            "planned_calls": 3,
        })

    # Third revision round, continuing from main round 2.
    for row in auxiliary:
        example_id = str(row["example_id"])

        jobs.append({
            "job_id": f"third_round::{example_id}",
            "experiment": "third_round",
            "example_id": example_id,
            "planned_calls": 1,
        })

    # Rewrite without explicit factuality critique.
    for row in auxiliary:
        example_id = str(row["example_id"])

        jobs.append({
            "job_id": f"no_critique::{example_id}",
            "experiment": "no_critique",
            "example_id": example_id,
            "planned_calls": 1,
        })

    # Two-round alternative factuality prompt.
    for row in auxiliary:
        example_id = str(row["example_id"])

        jobs.append({
            "job_id": f"alternative_prompt::{example_id}",
            "experiment": "alternative_prompt",
            "example_id": example_id,
            "planned_calls": 2,
        })

    return jobs


def main() -> None:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = read_jsonl(MANIFEST_PATH)

    if len(manifest) != 2238:
        raise RuntimeError(
            f"Expected 2238 manifest rows, found {len(manifest)}"
        )

    example_ids = [
        str(row["example_id"])
        for row in manifest
    ]

    if len(set(example_ids)) != len(example_ids):
        raise RuntimeError(
            "Duplicate example IDs in main manifest"
        )

    auxiliary = build_auxiliary_subset(manifest)
    jobs = build_jobs(manifest, auxiliary)

    write_jsonl(AUX_PATH, auxiliary)
    write_jsonl(JOBS_PATH, jobs)

    experiment_job_counts = Counter(
        row["experiment"]
        for row in jobs
    )

    experiment_call_counts: Counter[str] = Counter()

    for row in jobs:
        experiment_call_counts[row["experiment"]] += int(
            row["planned_calls"]
        )

    models = [
        "qwen3_8b",
        "mistral_7b",
        "gemma3_12b",
    ]

    summary_rows: list[dict[str, Any]] = []

    for experiment in (
        "main",
        "stochastic",
        "third_round",
        "no_critique",
        "alternative_prompt",
    ):
        calls_per_model = experiment_call_counts[experiment]

        summary_rows.append({
            "experiment": experiment,
            "jobs_per_model": experiment_job_counts[experiment],
            "calls_per_model": calls_per_model,
            "models": len(models),
            "total_calls": calls_per_model * len(models),
        })

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "experiment",
                "jobs_per_model",
                "calls_per_model",
                "models",
                "total_calls",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    total_per_model = sum(
        int(row["planned_calls"])
        for row in jobs
    )

    total_all_models = total_per_model * len(models)

    auxiliary_distribution = Counter(
        (
            str(row.get("dataset", "")),
            str(row.get("task", "")),
            label_of(row),
        )
        for row in auxiliary
    )

    audit_lines = [
        "RIFT GENERATION PLAN AUDIT",
        f"seed: {SEED}",
        "",
        f"main manifest rows: {len(manifest)}",
        f"auxiliary subset rows: {len(auxiliary)}",
        f"job rows per model: {len(jobs)}",
        f"generation calls per model: {total_per_model}",
        f"number of models: {len(models)}",
        f"total generation calls: {total_all_models}",
        "",
        "EXPECTED TOTAL: 23088",
        f"MATCH: {total_all_models == 23088}",
        "",
        "AUXILIARY SUBSET DISTRIBUTION",
    ]

    for key, value in sorted(
        auxiliary_distribution.items()
    ):
        dataset, task, label = key

        audit_lines.append(
            f"{dataset}\t{task}\tlabel={label}\tn={value}"
        )

    AUDIT_PATH.write_text(
        "\n".join(audit_lines) + "\n",
        encoding="utf-8",
    )

    print("=== GENERATION PLAN CREATED ===")
    print(f"Manifest rows:       {len(manifest)}")
    print(f"Auxiliary subset:    {len(auxiliary)}")
    print(f"Jobs per model:      {len(jobs)}")
    print(f"Calls per model:     {total_per_model}")
    print(f"All-model calls:     {total_all_models}")
    print(f"Jobs file:           {JOBS_PATH}")
    print(f"Audit:               {AUDIT_PATH}")


if __name__ == "__main__":
    main()
