from __future__ import annotations

import csv
import difflib
import hashlib
import itertools
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any, Iterable


ROOT = Path("/home/tahiti/RIFT")

MANIFEST_PATH = (
    ROOT
    / "data"
    / "manifests"
    / "rift_eval_2238.jsonl"
)

AUXILIARY_PATH = (
    ROOT
    / "data"
    / "experiment_plan"
    / "auxiliary_subset_460.jsonl"
)

PLAN_PATH = (
    ROOT
    / "data"
    / "experiment_plan"
    / "generation_jobs.jsonl"
)

GENERATIONS_ROOT = (
    ROOT
    / "outputs"
    / "generations"
)

OUT = ROOT / "outputs" / "statistics"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    "qwen3_8b",
    "mistral_7b",
    "gemma3_12b",
]

EXPERIMENTS = [
    "main",
    "stochastic",
    "third_round",
    "no_critique",
    "alternative_prompt",
]

REVISION_EXPERIMENTS = {
    "main",
    "third_round",
    "alternative_prompt",
}

BOOTSTRAP_RESAMPLES = 1000
SEED = 42


# ---------------------------------------------------------------------
# General I/O
# ---------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    if not path.is_file():
        return rows

    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                print(
                    f"[WARN] malformed JSONL line skipped: "
                    f"{path}:{line_no}: {exc}"
                )
                continue

            if isinstance(value, dict):
                rows.append(value)

    return rows


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if fieldnames is None:
        fieldnames = []
        seen = set()

        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()

        for row in rows:
            writer.writerow({
                key: row.get(key, "")
                for key in fieldnames
            })


def safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(result):
        return None

    return result


def safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    return str(value).strip()


def normalized_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def label_value(row: dict[str, Any]) -> int:
    try:
        return int(row.get("label_hallucination", 0))
    except (TypeError, ValueError):
        return 0


# ---------------------------------------------------------------------
# Text statistics
# ---------------------------------------------------------------------
def word_tokens(
    text: str,
    limit: int = 2048,
) -> list[str]:
    tokens = re.findall(
        r"\w+",
        text.lower(),
        flags=re.UNICODE,
    )

    return tokens[:limit]


def word_count(text: str) -> int:
    return len(
        re.findall(
            r"\w+",
            text,
            flags=re.UNICODE,
        )
    )


def sentence_count(text: str) -> int:
    text = normalized_space(text)

    if not text:
        return 0

    parts = [
        item.strip()
        for item in re.split(
            r"(?<=[.!?])\s+|\n+",
            text,
        )
        if item.strip()
    ]

    return max(1, len(parts))


def word_similarity(
    left: str,
    right: str,
) -> float:
    left_tokens = word_tokens(left)
    right_tokens = word_tokens(right)

    if not left_tokens and not right_tokens:
        return 1.0

    if not left_tokens or not right_tokens:
        return 0.0

    return difflib.SequenceMatcher(
        None,
        left_tokens,
        right_tokens,
        autojunk=False,
    ).ratio()


def word_distance(
    left: str,
    right: str,
) -> float:
    return 1.0 - word_similarity(left, right)


def lexical_jaccard(
    left: str,
    right: str,
) -> float:
    left_set = set(word_tokens(left))
    right_set = set(word_tokens(right))

    if not left_set and not right_set:
        return 1.0

    union = left_set | right_set

    if not union:
        return 1.0

    return len(left_set & right_set) / len(union)


def lexical_jaccard_distance(
    left: str,
    right: str,
) -> float:
    return 1.0 - lexical_jaccard(left, right)


def text_sha1(text: str) -> str:
    return hashlib.sha1(
        text.encode("utf-8")
    ).hexdigest()


def output_text(row: dict[str, Any]) -> str:
    experiment = clean_text(
        row.get("experiment")
    )

    if experiment == "stochastic":
        return clean_text(
            row.get(
                "sample_text",
                row.get("raw_output", ""),
            )
        )

    return clean_text(
        row.get(
            "revised_response",
            row.get("raw_output", ""),
        )
    )


def source_text(row: dict[str, Any]) -> str:
    return clean_text(
        row.get("source_response", "")
    )


# ---------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------
def percentile(
    values: Iterable[float],
    fraction: float,
) -> float | None:
    ordered = sorted(values)

    if not ordered:
        return None

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    weight = position - lower

    return (
        ordered[lower] * (1.0 - weight)
        + ordered[upper] * weight
    )


def numeric_values(
    rows: Iterable[dict[str, Any]],
    field: str,
) -> list[float]:
    values: list[float] = []

    for row in rows:
        value = safe_float(row.get(field))

        if value is not None:
            values.append(value)

    return values


def add_distribution(
    target: dict[str, Any],
    prefix: str,
    values: list[float],
) -> None:
    if not values:
        target[f"{prefix}_n"] = 0
        target[f"{prefix}_mean"] = ""
        target[f"{prefix}_median"] = ""
        target[f"{prefix}_p25"] = ""
        target[f"{prefix}_p75"] = ""
        target[f"{prefix}_p95"] = ""
        target[f"{prefix}_min"] = ""
        target[f"{prefix}_max"] = ""
        return

    target[f"{prefix}_n"] = len(values)
    target[f"{prefix}_mean"] = mean(values)
    target[f"{prefix}_median"] = median(values)
    target[f"{prefix}_p25"] = percentile(
        values,
        0.25,
    )
    target[f"{prefix}_p75"] = percentile(
        values,
        0.75,
    )
    target[f"{prefix}_p95"] = percentile(
        values,
        0.95,
    )
    target[f"{prefix}_min"] = min(values)
    target[f"{prefix}_max"] = max(values)


def stable_seed(text: str) -> int:
    digest = hashlib.sha1(
        text.encode("utf-8")
    ).hexdigest()

    return int(digest[:8], 16)


def cohen_d(
    group_0: list[float],
    group_1: list[float],
) -> float | None:
    if len(group_0) < 2 or len(group_1) < 2:
        return None

    sd_0 = stdev(group_0)
    sd_1 = stdev(group_1)

    numerator = (
        (len(group_0) - 1) * sd_0**2
        + (len(group_1) - 1) * sd_1**2
    )

    denominator = (
        len(group_0)
        + len(group_1)
        - 2
    )

    if denominator <= 0:
        return None

    pooled_variance = numerator / denominator

    if pooled_variance <= 0:
        return 0.0

    return (
        mean(group_1) - mean(group_0)
    ) / math.sqrt(pooled_variance)


def bootstrap_mean_difference(
    group_0: list[float],
    group_1: list[float],
    seed_name: str,
) -> tuple[float | None, float | None]:
    if not group_0 or not group_1:
        return None, None

    rng = random.Random(
        stable_seed(seed_name)
    )

    differences: list[float] = []

    n_0 = len(group_0)
    n_1 = len(group_1)

    for _ in range(BOOTSTRAP_RESAMPLES):
        sample_0 = [
            group_0[rng.randrange(n_0)]
            for _ in range(n_0)
        ]

        sample_1 = [
            group_1[rng.randrange(n_1)]
            for _ in range(n_1)
        ]

        differences.append(
            mean(sample_1) - mean(sample_0)
        )

    return (
        percentile(differences, 0.025),
        percentile(differences, 0.975),
    )


# ---------------------------------------------------------------------
# Expected call IDs
# ---------------------------------------------------------------------
def experiment_indices(
    experiment: str,
) -> list[int]:
    if experiment == "main":
        return [1, 2]

    if experiment == "stochastic":
        return [1, 2, 3]

    if experiment == "third_round":
        return [3]

    if experiment == "no_critique":
        return [1]

    if experiment == "alternative_prompt":
        return [1, 2]

    raise ValueError(
        f"Unknown experiment: {experiment}"
    )


def expected_call_ids(
    model: str,
    plan_rows: list[dict[str, Any]],
) -> set[str]:
    result = set()

    for job in plan_rows:
        experiment = clean_text(
            job.get("experiment")
        )

        example_id = clean_text(
            job.get("example_id")
        )

        for index in experiment_indices(
            experiment
        ):
            result.add(
                f"{model}::{experiment}::"
                f"{example_id}::{index}"
            )

    return result


# ---------------------------------------------------------------------
# Per-call enrichment
# ---------------------------------------------------------------------
def enrich_call(
    row: dict[str, Any],
) -> dict[str, Any]:
    source = source_text(row)
    output = output_text(row)
    critique = clean_text(
        row.get("critique", "")
    )

    generated_tokens = safe_int(
        row.get("generated_tokens")
    )

    max_new_tokens = safe_int(
        row.get("max_new_tokens")
    )

    latency = safe_float(
        row.get("latency_seconds")
    )

    peak_vram_bytes = safe_float(
        row.get("peak_vram_bytes")
    )

    experiment = clean_text(
        row.get("experiment")
    )

    json_applicable = (
        experiment in REVISION_EXPERIMENTS
    )

    json_parse_ok: bool | None

    if json_applicable:
        json_parse_ok = (
            row.get("json_parse_ok") is True
        )
    else:
        json_parse_ok = None

    truncated = False

    if (
        generated_tokens is not None
        and max_new_tokens is not None
        and max_new_tokens > 0
    ):
        truncated = (
            generated_tokens >= max_new_tokens
        )

    source_words = word_count(source)
    output_words = word_count(output)

    result = {
        "call_id": clean_text(
            row.get("call_id")
        ),
        "model_key": clean_text(
            row.get("model_key")
        ),
        "model_name": clean_text(
            row.get("model_name")
        ),
        "experiment": experiment,
        "call_index": safe_int(
            row.get("call_index")
        ),
        "example_id": clean_text(
            row.get("example_id")
        ),
        "dataset": clean_text(
            row.get("dataset")
        ),
        "task": clean_text(
            row.get("task")
        ),
        "split": clean_text(
            row.get("split")
        ),
        "label_hallucination": label_value(
            row
        ),
        "prompt_tokens": safe_int(
            row.get("prompt_tokens")
        ),
        "generated_tokens": generated_tokens,
        "max_new_tokens": max_new_tokens,
        "latency_seconds": latency,
        "peak_vram_gib": (
            peak_vram_bytes / 2**30
            if peak_vram_bytes is not None
            else None
        ),
        "seed": safe_int(
            row.get("seed")
        ),
        "json_applicable": json_applicable,
        "json_parse_ok": json_parse_ok,
        "output_nonempty": bool(output),
        "truncated": truncated,
        "source_chars": len(source),
        "output_chars": len(output),
        "source_words": source_words,
        "output_words": output_words,
        "delta_words": output_words - source_words,
        "source_sentences": sentence_count(source),
        "output_sentences": sentence_count(output),
        "critique_words": word_count(critique),
        "exact_copy": (
            bool(source)
            and normalized_space(source)
            == normalized_space(output)
        ),
        "word_similarity": (
            word_similarity(source, output)
            if source
            else None
        ),
        "word_edit_distance": (
            word_distance(source, output)
            if source
            else None
        ),
        "lexical_jaccard": (
            lexical_jaccard(source, output)
            if source
            else None
        ),
        "output_sha1": text_sha1(output),
    }

    if (
        generated_tokens is not None
        and latency is not None
        and latency > 0
    ):
        result["generated_tokens_per_second"] = (
            generated_tokens / latency
        )
    else:
        result["generated_tokens_per_second"] = None

    return result


# ---------------------------------------------------------------------
# Group summaries
# ---------------------------------------------------------------------
def summarize_call_groups(
    rows: list[dict[str, Any]],
    group_fields: list[str],
) -> list[dict[str, Any]]:
    groups: dict[
        tuple[Any, ...],
        list[dict[str, Any]],
    ] = defaultdict(list)

    for row in rows:
        key = tuple(
            row.get(field, "")
            for field in group_fields
        )

        groups[key].append(row)

    output: list[dict[str, Any]] = []

    for key, group in sorted(
        groups.items(),
        key=lambda item: tuple(
            str(value)
            for value in item[0]
        ),
    ):
        summary = {
            field: value
            for field, value in zip(
                group_fields,
                key,
            )
        }

        summary["n_calls"] = len(group)

        summary["output_nonempty_rate"] = (
            sum(
                bool(row.get("output_nonempty"))
                for row in group
            )
            / len(group)
        )

        summary["truncation_rate"] = (
            sum(
                bool(row.get("truncated"))
                for row in group
            )
            / len(group)
        )

        summary["exact_copy_rate"] = (
            sum(
                bool(row.get("exact_copy"))
                for row in group
            )
            / len(group)
        )

        json_rows = [
            row
            for row in group
            if row.get("json_applicable")
        ]

        summary["json_applicable_n"] = len(
            json_rows
        )

        if json_rows:
            summary["json_parse_rate"] = (
                sum(
                    row.get("json_parse_ok") is True
                    for row in json_rows
                )
                / len(json_rows)
            )
        else:
            summary["json_parse_rate"] = ""

        prompt_tokens = numeric_values(
            group,
            "prompt_tokens",
        )

        generated_tokens = numeric_values(
            group,
            "generated_tokens",
        )

        latencies = numeric_values(
            group,
            "latency_seconds",
        )

        peak_vram = numeric_values(
            group,
            "peak_vram_gib",
        )

        summary["prompt_tokens_total"] = sum(
            prompt_tokens
        )

        summary["generated_tokens_total"] = sum(
            generated_tokens
        )

        summary["model_inference_hours"] = (
            sum(latencies) / 3600.0
        )

        summary["aggregate_generated_tokens_per_second"] = (
            sum(generated_tokens) / sum(latencies)
            if latencies and sum(latencies) > 0
            else ""
        )

        summary["peak_vram_max_gib"] = (
            max(peak_vram)
            if peak_vram
            else ""
        )

        for field in [
            "prompt_tokens",
            "generated_tokens",
            "latency_seconds",
            "generated_tokens_per_second",
            "source_words",
            "output_words",
            "delta_words",
            "critique_words",
            "word_edit_distance",
            "lexical_jaccard",
        ]:
            add_distribution(
                summary,
                field,
                numeric_values(group, field),
            )

        output.append(summary)

    return output


# ---------------------------------------------------------------------
# Revision trajectory construction
# ---------------------------------------------------------------------
def build_two_round_trajectories(
    raw_lookup: dict[
        tuple[str, str, str, int],
        dict[str, Any],
    ],
    experiment: str,
) -> list[dict[str, Any]]:
    keys = {
        (
            model,
            example_id,
        )
        for (
            model,
            exp,
            example_id,
            call_index,
        ) in raw_lookup
        if exp == experiment
        and call_index in {1, 2}
    }

    trajectories: list[dict[str, Any]] = []

    for model, example_id in sorted(keys):
        round_1 = raw_lookup.get(
            (
                model,
                experiment,
                example_id,
                1,
            )
        )

        round_2 = raw_lookup.get(
            (
                model,
                experiment,
                example_id,
                2,
            )
        )

        if round_1 is None or round_2 is None:
            continue

        y0 = source_text(round_1)
        y1 = output_text(round_1)
        y2 = output_text(round_2)

        d01 = word_distance(y0, y1)
        d12 = word_distance(y1, y2)
        d02 = word_distance(y0, y2)

        path_length = d01 + d12

        trajectories.append({
            "model_key": model,
            "experiment": experiment,
            "example_id": example_id,
            "dataset": clean_text(
                round_1.get("dataset")
            ),
            "task": clean_text(
                round_1.get("task")
            ),
            "split": clean_text(
                round_1.get("split")
            ),
            "label_hallucination": label_value(
                round_1
            ),
            "y0_words": word_count(y0),
            "y1_words": word_count(y1),
            "y2_words": word_count(y2),
            "d01_word_edit": d01,
            "d12_word_edit": d12,
            "d02_word_edit": d02,
            "trajectory_length": path_length,
            "endpoint_distance": d02,
            "path_to_endpoint_ratio": (
                path_length / d02
                if d02 > 1e-12
                else (
                    0.0
                    if path_length == 0
                    else ""
                )
            ),
            "stabilization_ratio": (
                d12 / d01
                if d01 > 1e-12
                else (
                    0.0
                    if d12 == 0
                    else ""
                )
            ),
            "round_1_exact_copy": (
                normalized_space(y0)
                == normalized_space(y1)
            ),
            "round_2_exact_copy": (
                normalized_space(y1)
                == normalized_space(y2)
            ),
            "round_1_critique_words": word_count(
                clean_text(
                    round_1.get("critique")
                )
            ),
            "round_2_critique_words": word_count(
                clean_text(
                    round_2.get("critique")
                )
            ),
            "round_1_generated_tokens": safe_int(
                round_1.get("generated_tokens")
            ),
            "round_2_generated_tokens": safe_int(
                round_2.get("generated_tokens")
            ),
            "round_1_latency_seconds": safe_float(
                round_1.get("latency_seconds")
            ),
            "round_2_latency_seconds": safe_float(
                round_2.get("latency_seconds")
            ),
            "dependency_continuity_ok": (
                normalized_space(
                    source_text(round_2)
                )
                == normalized_space(y1)
            ),
        })

    return trajectories


def summarize_numeric_groups(
    rows: list[dict[str, Any]],
    group_fields: list[str],
    numeric_fields: list[str],
) -> list[dict[str, Any]]:
    groups: dict[
        tuple[Any, ...],
        list[dict[str, Any]],
    ] = defaultdict(list)

    for row in rows:
        key = tuple(
            row.get(field, "")
            for field in group_fields
        )

        groups[key].append(row)

    output: list[dict[str, Any]] = []

    for key, group in sorted(
        groups.items(),
        key=lambda item: tuple(
            str(value)
            for value in item[0]
        ),
    ):
        summary = {
            field: value
            for field, value in zip(
                group_fields,
                key,
            )
        }

        summary["n"] = len(group)

        for field in numeric_fields:
            add_distribution(
                summary,
                field,
                numeric_values(group, field),
            )

        output.append(summary)

    return output


# ---------------------------------------------------------------------
# Third-round statistics
# ---------------------------------------------------------------------
def build_third_round_rows(
    raw_lookup: dict[
        tuple[str, str, str, int],
        dict[str, Any],
    ],
    main_trajectories: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    main_lookup = {
        (
            row["model_key"],
            row["example_id"],
        ): row
        for row in main_trajectories
    }

    output: list[dict[str, Any]] = []

    for (
        model,
        experiment,
        example_id,
        call_index,
    ), third in sorted(raw_lookup.items()):
        if (
            experiment != "third_round"
            or call_index != 3
        ):
            continue

        main_row = main_lookup.get(
            (model, example_id)
        )

        main_round_2 = raw_lookup.get(
            (
                model,
                "main",
                example_id,
                2,
            )
        )

        if main_row is None or main_round_2 is None:
            continue

        y2 = output_text(main_round_2)
        y3 = output_text(third)

        d23 = word_distance(y2, y3)

        d12 = safe_float(
            main_row.get("d12_word_edit")
        )

        trajectory_012 = safe_float(
            main_row.get("trajectory_length")
        )

        output.append({
            "model_key": model,
            "example_id": example_id,
            "dataset": clean_text(
                third.get("dataset")
            ),
            "task": clean_text(
                third.get("task")
            ),
            "label_hallucination": label_value(
                third
            ),
            "d23_word_edit": d23,
            "trajectory_length_0123": (
                trajectory_012 + d23
                if trajectory_012 is not None
                else None
            ),
            "third_to_second_ratio": (
                d23 / d12
                if d12 is not None and d12 > 1e-12
                else (
                    0.0
                    if d23 == 0
                    else ""
                )
            ),
            "round_3_exact_copy": (
                normalized_space(y2)
                == normalized_space(y3)
            ),
            "round_3_critique_words": word_count(
                clean_text(
                    third.get("critique")
                )
            ),
            "round_3_generated_tokens": safe_int(
                third.get("generated_tokens")
            ),
            "round_3_latency_seconds": safe_float(
                third.get("latency_seconds")
            ),
            "dependency_continuity_ok": (
                normalized_space(
                    source_text(third)
                )
                == normalized_space(y2)
            ),
        })

    return output


# ---------------------------------------------------------------------
# Stochastic diversity
# ---------------------------------------------------------------------
def build_stochastic_rows(
    raw_lookup: dict[
        tuple[str, str, str, int],
        dict[str, Any],
    ],
) -> list[dict[str, Any]]:
    groups: dict[
        tuple[str, str],
        list[dict[str, Any]],
    ] = defaultdict(list)

    for (
        model,
        experiment,
        example_id,
        call_index,
    ), row in raw_lookup.items():
        if experiment == "stochastic":
            groups[
                (
                    model,
                    example_id,
                )
            ].append(row)

    output: list[dict[str, Any]] = []

    for (
        model,
        example_id,
    ), rows in sorted(groups.items()):
        rows = sorted(
            rows,
            key=lambda row: int(
                row.get("call_index", 0)
            ),
        )

        texts = [
            output_text(row)
            for row in rows
        ]

        edit_distances = []
        jaccard_distances = []

        for left, right in itertools.combinations(
            texts,
            2,
        ):
            edit_distances.append(
                word_distance(left, right)
            )

            jaccard_distances.append(
                lexical_jaccard_distance(
                    left,
                    right,
                )
            )

        first = rows[0]

        output.append({
            "model_key": model,
            "example_id": example_id,
            "dataset": clean_text(
                first.get("dataset")
            ),
            "task": clean_text(
                first.get("task")
            ),
            "label_hallucination": label_value(
                first
            ),
            "sample_count": len(rows),
            "pair_count": len(edit_distances),
            "mean_pairwise_word_edit": (
                mean(edit_distances)
                if edit_distances
                else ""
            ),
            "max_pairwise_word_edit": (
                max(edit_distances)
                if edit_distances
                else ""
            ),
            "mean_pairwise_jaccard_distance": (
                mean(jaccard_distances)
                if jaccard_distances
                else ""
            ),
            "mean_sample_words": mean([
                word_count(text)
                for text in texts
            ]),
            "mean_generated_tokens": mean([
                safe_int(
                    row.get("generated_tokens")
                ) or 0
                for row in rows
            ]),
            "all_samples_identical": (
                len({
                    normalized_space(text)
                    for text in texts
                })
                == 1
            ),
        })

    return output


# ---------------------------------------------------------------------
# Auxiliary ablation comparison
# ---------------------------------------------------------------------
def build_ablation_rows(
    raw_lookup: dict[
        tuple[str, str, str, int],
        dict[str, Any],
    ],
    main_trajectories: list[dict[str, Any]],
    alternative_trajectories: list[dict[str, Any]],
    third_rows: list[dict[str, Any]],
    stochastic_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    main_lookup = {
        (
            row["model_key"],
            row["example_id"],
        ): row
        for row in main_trajectories
    }

    alt_lookup = {
        (
            row["model_key"],
            row["example_id"],
        ): row
        for row in alternative_trajectories
    }

    third_lookup = {
        (
            row["model_key"],
            row["example_id"],
        ): row
        for row in third_rows
    }

    stochastic_lookup = {
        (
            row["model_key"],
            row["example_id"],
        ): row
        for row in stochastic_rows
    }

    output: list[dict[str, Any]] = []

    for (
        model,
        experiment,
        example_id,
        call_index,
    ), no_critique in sorted(
        raw_lookup.items()
    ):
        if experiment != "no_critique":
            continue

        main_row = main_lookup.get(
            (model, example_id)
        )

        alt_row = alt_lookup.get(
            (model, example_id)
        )

        third_row = third_lookup.get(
            (model, example_id)
        )

        stochastic_row = stochastic_lookup.get(
            (model, example_id)
        )

        original = source_text(no_critique)
        rewritten = output_text(no_critique)

        row = {
            "model_key": model,
            "example_id": example_id,
            "dataset": clean_text(
                no_critique.get("dataset")
            ),
            "task": clean_text(
                no_critique.get("task")
            ),
            "label_hallucination": label_value(
                no_critique
            ),
            "no_critique_d01": word_distance(
                original,
                rewritten,
            ),
            "no_critique_exact_copy": (
                normalized_space(original)
                == normalized_space(rewritten)
            ),
        }

        if main_row is not None:
            row.update({
                "main_d01": main_row.get(
                    "d01_word_edit"
                ),
                "main_d12": main_row.get(
                    "d12_word_edit"
                ),
                "main_d02": main_row.get(
                    "d02_word_edit"
                ),
                "main_trajectory_length": (
                    main_row.get(
                        "trajectory_length"
                    )
                ),
                "main_stabilization_ratio": (
                    main_row.get(
                        "stabilization_ratio"
                    )
                ),
            })

        if alt_row is not None:
            row.update({
                "alternative_d01": alt_row.get(
                    "d01_word_edit"
                ),
                "alternative_d12": alt_row.get(
                    "d12_word_edit"
                ),
                "alternative_d02": alt_row.get(
                    "d02_word_edit"
                ),
                "alternative_trajectory_length": (
                    alt_row.get(
                        "trajectory_length"
                    )
                ),
                "alternative_stabilization_ratio": (
                    alt_row.get(
                        "stabilization_ratio"
                    )
                ),
            })

        if third_row is not None:
            row.update({
                "third_d23": third_row.get(
                    "d23_word_edit"
                ),
                "third_to_second_ratio": (
                    third_row.get(
                        "third_to_second_ratio"
                    )
                ),
            })

        if stochastic_row is not None:
            row.update({
                "stochastic_mean_pairwise_edit": (
                    stochastic_row.get(
                        "mean_pairwise_word_edit"
                    )
                ),
                "stochastic_mean_pairwise_jaccard_distance": (
                    stochastic_row.get(
                        "mean_pairwise_jaccard_distance"
                    )
                ),
            })

        output.append(row)

    return output


# ---------------------------------------------------------------------
# Label-separation summaries
# ---------------------------------------------------------------------
def build_label_separation(
    rows: list[dict[str, Any]],
    features: list[str],
    source_name: str,
) -> list[dict[str, Any]]:
    expanded = list(rows)

    for row in rows:
        copied = dict(row)
        copied["dataset"] = "ALL"
        expanded.append(copied)

    groups: dict[
        tuple[str, str],
        list[dict[str, Any]],
    ] = defaultdict(list)

    for row in expanded:
        groups[
            (
                clean_text(
                    row.get("model_key")
                ),
                clean_text(
                    row.get("dataset")
                ),
            )
        ].append(row)

    output: list[dict[str, Any]] = []

    for (
        model,
        dataset,
    ), group in sorted(groups.items()):
        for feature in features:
            values_0 = [
                value
                for row in group
                if label_value(row) == 0
                for value in [
                    safe_float(
                        row.get(feature)
                    )
                ]
                if value is not None
            ]

            values_1 = [
                value
                for row in group
                if label_value(row) == 1
                for value in [
                    safe_float(
                        row.get(feature)
                    )
                ]
                if value is not None
            ]

            if not values_0 or not values_1:
                continue

            difference = (
                mean(values_1)
                - mean(values_0)
            )

            ci_low, ci_high = (
                bootstrap_mean_difference(
                    values_0,
                    values_1,
                    seed_name=(
                        f"{source_name}-"
                        f"{model}-"
                        f"{dataset}-"
                        f"{feature}"
                    ),
                )
            )

            output.append({
                "source": source_name,
                "model_key": model,
                "dataset": dataset,
                "feature": feature,
                "n_label_0": len(values_0),
                "n_label_1": len(values_1),
                "mean_label_0": mean(values_0),
                "mean_label_1": mean(values_1),
                "median_label_0": median(
                    values_0
                ),
                "median_label_1": median(
                    values_1
                ),
                "mean_difference_1_minus_0": (
                    difference
                ),
                "bootstrap_ci_95_low": ci_low,
                "bootstrap_ci_95_high": (
                    ci_high
                ),
                "cohen_d": cohen_d(
                    values_0,
                    values_1,
                ),
            })

    return output


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main() -> None:
    manifest = read_jsonl(MANIFEST_PATH)
    auxiliary = read_jsonl(AUXILIARY_PATH)
    plan = read_jsonl(PLAN_PATH)

    if len(manifest) != 2238:
        raise RuntimeError(
            f"Expected 2238 manifest rows, "
            f"found {len(manifest)}"
        )

    if len(auxiliary) != 460:
        raise RuntimeError(
            f"Expected 460 auxiliary rows, "
            f"found {len(auxiliary)}"
        )

    integrity_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    unexpected_rows: list[dict[str, Any]] = []
    duplicate_rows: list[dict[str, Any]] = []

    all_unique_raw: list[dict[str, Any]] = []
    all_call_metrics: list[dict[str, Any]] = []
    suspicious_rows: list[dict[str, Any]] = []

    raw_lookup: dict[
        tuple[str, str, str, int],
        dict[str, Any],
    ] = {}

    for model in MODELS:
        calls_path = (
            GENERATIONS_ROOT
            / model
            / "calls.jsonl"
        )

        failures_path = (
            GENERATIONS_ROOT
            / model
            / "failures.jsonl"
        )

        raw_rows = read_jsonl(calls_path)
        failure_rows = read_jsonl(
            failures_path
        )

        call_id_counts = Counter(
            clean_text(
                row.get("call_id")
            )
            for row in raw_rows
            if clean_text(
                row.get("call_id")
            )
        )

        for call_id, count in sorted(
            call_id_counts.items()
        ):
            if count > 1:
                duplicate_rows.append({
                    "model_key": model,
                    "call_id": call_id,
                    "count": count,
                })

        unique = {}

        for row in raw_rows:
            call_id = clean_text(
                row.get("call_id")
            )

            if call_id:
                unique[call_id] = row

        expected = expected_call_ids(
            model,
            plan,
        )

        actual = set(unique)

        missing = sorted(
            expected - actual
        )

        unexpected = sorted(
            actual - expected
        )

        for call_id in missing:
            missing_rows.append({
                "model_key": model,
                "call_id": call_id,
            })

        for call_id in unexpected:
            unexpected_rows.append({
                "model_key": model,
                "call_id": call_id,
            })

        integrity_rows.append({
            "model_key": model,
            "raw_call_rows": len(raw_rows),
            "unique_call_rows": len(unique),
            "duplicate_rows": (
                len(raw_rows) - len(unique)
            ),
            "expected_calls": len(expected),
            "missing_calls": len(missing),
            "unexpected_calls": len(
                unexpected
            ),
            "failure_log_rows": len(
                failure_rows
            ),
            "complete": (
                len(missing) == 0
                and len(unexpected) == 0
                and len(failure_rows) == 0
            ),
        })

        for row in unique.values():
            all_unique_raw.append(row)

            metric = enrich_call(row)
            all_call_metrics.append(metric)

            model_key = clean_text(
                row.get("model_key")
            )

            experiment = clean_text(
                row.get("experiment")
            )

            example_id = clean_text(
                row.get("example_id")
            )

            call_index = safe_int(
                row.get("call_index")
            )

            if call_index is not None:
                raw_lookup[
                    (
                        model_key,
                        experiment,
                        example_id,
                        call_index,
                    )
                ] = row

            reasons = []

            if not metric["output_nonempty"]:
                reasons.append("empty_output")

            if metric["truncated"]:
                reasons.append(
                    "max_new_tokens_reached"
                )

            if (
                metric["json_applicable"]
                and metric["json_parse_ok"] is False
            ):
                reasons.append(
                    "json_parse_failed"
                )

            if reasons:
                suspicious_rows.append({
                    "model_key": model_key,
                    "experiment": experiment,
                    "call_id": metric[
                        "call_id"
                    ],
                    "example_id": example_id,
                    "dataset": metric[
                        "dataset"
                    ],
                    "task": metric["task"],
                    "reasons": "|".join(
                        reasons
                    ),
                    "generated_tokens": (
                        metric[
                            "generated_tokens"
                        ]
                    ),
                    "max_new_tokens": (
                        metric[
                            "max_new_tokens"
                        ]
                    ),
                    "output_words": (
                        metric[
                            "output_words"
                        ]
                    ),
                    "raw_output_preview": (
                        output_text(row)[:500]
                    ),
                })

    # ------------------------------------------------------------
    # Basic integrity outputs
    # ------------------------------------------------------------
    write_csv(
        OUT / "generation_integrity.csv",
        integrity_rows,
    )

    write_csv(
        OUT / "missing_calls.csv",
        missing_rows,
        fieldnames=[
            "model_key",
            "call_id",
        ],
    )

    write_csv(
        OUT / "unexpected_calls.csv",
        unexpected_rows,
        fieldnames=[
            "model_key",
            "call_id",
        ],
    )

    write_csv(
        OUT / "duplicate_calls.csv",
        duplicate_rows,
        fieldnames=[
            "model_key",
            "call_id",
            "count",
        ],
    )

    write_csv(
        OUT / "suspicious_outputs.csv",
        suspicious_rows,
    )

    write_csv(
        OUT / "generation_call_metrics.csv",
        all_call_metrics,
    )

    # ------------------------------------------------------------
    # Generation cost / quality summaries
    # ------------------------------------------------------------
    summary_model_experiment = (
        summarize_call_groups(
            all_call_metrics,
            [
                "model_key",
                "experiment",
            ],
        )
    )

    summary_dataset = summarize_call_groups(
        all_call_metrics,
        [
            "model_key",
            "experiment",
            "dataset",
        ],
    )

    summary_task = summarize_call_groups(
        all_call_metrics,
        [
            "model_key",
            "experiment",
            "dataset",
            "task",
        ],
    )

    write_csv(
        OUT
        / "generation_summary_by_model_experiment.csv",
        summary_model_experiment,
    )

    write_csv(
        OUT
        / "generation_summary_by_dataset.csv",
        summary_dataset,
    )

    write_csv(
        OUT
        / "generation_summary_by_task.csv",
        summary_task,
    )

    # ------------------------------------------------------------
    # Main and alternative trajectories
    # ------------------------------------------------------------
    main_trajectories = (
        build_two_round_trajectories(
            raw_lookup,
            experiment="main",
        )
    )

    alternative_trajectories = (
        build_two_round_trajectories(
            raw_lookup,
            experiment="alternative_prompt",
        )
    )

    write_csv(
        OUT / "main_trajectories.csv",
        main_trajectories,
    )

    write_csv(
        OUT
        / "alternative_prompt_trajectories.csv",
        alternative_trajectories,
    )

    trajectory_features = [
        "d01_word_edit",
        "d12_word_edit",
        "d02_word_edit",
        "trajectory_length",
        "endpoint_distance",
        "path_to_endpoint_ratio",
        "stabilization_ratio",
        "round_1_critique_words",
        "round_2_critique_words",
    ]

    main_trajectory_summary = (
        summarize_numeric_groups(
            main_trajectories,
            [
                "model_key",
                "dataset",
                "task",
                "label_hallucination",
            ],
            trajectory_features,
        )
    )

    alternative_trajectory_summary = (
        summarize_numeric_groups(
            alternative_trajectories,
            [
                "model_key",
                "dataset",
                "task",
                "label_hallucination",
            ],
            trajectory_features,
        )
    )

    write_csv(
        OUT
        / "main_trajectory_summary.csv",
        main_trajectory_summary,
    )

    write_csv(
        OUT
        / "alternative_prompt_trajectory_summary.csv",
        alternative_trajectory_summary,
    )

    # ------------------------------------------------------------
    # Third round
    # ------------------------------------------------------------
    third_rows = build_third_round_rows(
        raw_lookup,
        main_trajectories,
    )

    write_csv(
        OUT / "third_round_metrics.csv",
        third_rows,
    )

    third_summary = summarize_numeric_groups(
        third_rows,
        [
            "model_key",
            "dataset",
            "task",
            "label_hallucination",
        ],
        [
            "d23_word_edit",
            "trajectory_length_0123",
            "third_to_second_ratio",
            "round_3_critique_words",
            "round_3_generated_tokens",
            "round_3_latency_seconds",
        ],
    )

    write_csv(
        OUT / "third_round_summary.csv",
        third_summary,
    )

    # ------------------------------------------------------------
    # Stochastic samples
    # ------------------------------------------------------------
    stochastic_rows = (
        build_stochastic_rows(
            raw_lookup
        )
    )

    write_csv(
        OUT
        / "stochastic_diversity_per_example.csv",
        stochastic_rows,
    )

    stochastic_summary = (
        summarize_numeric_groups(
            stochastic_rows,
            [
                "model_key",
                "dataset",
                "task",
                "label_hallucination",
            ],
            [
                "mean_pairwise_word_edit",
                "max_pairwise_word_edit",
                "mean_pairwise_jaccard_distance",
                "mean_sample_words",
                "mean_generated_tokens",
            ],
        )
    )

    write_csv(
        OUT
        / "stochastic_diversity_summary.csv",
        stochastic_summary,
    )

    # ------------------------------------------------------------
    # Combined auxiliary ablation table
    # ------------------------------------------------------------
    ablation_rows = build_ablation_rows(
        raw_lookup,
        main_trajectories,
        alternative_trajectories,
        third_rows,
        stochastic_rows,
    )

    write_csv(
        OUT
        / "auxiliary_ablation_per_example.csv",
        ablation_rows,
    )

    ablation_numeric_fields = [
        "main_d01",
        "main_d12",
        "main_d02",
        "main_trajectory_length",
        "main_stabilization_ratio",
        "no_critique_d01",
        "alternative_d01",
        "alternative_d12",
        "alternative_d02",
        "alternative_trajectory_length",
        "alternative_stabilization_ratio",
        "third_d23",
        "third_to_second_ratio",
        "stochastic_mean_pairwise_edit",
        "stochastic_mean_pairwise_jaccard_distance",
    ]

    ablation_summary = (
        summarize_numeric_groups(
            ablation_rows,
            [
                "model_key",
                "dataset",
                "task",
                "label_hallucination",
            ],
            ablation_numeric_fields,
        )
    )

    write_csv(
        OUT
        / "auxiliary_ablation_summary.csv",
        ablation_summary,
    )

    # ------------------------------------------------------------
    # Preliminary label-separation statistics
    # ------------------------------------------------------------
    main_separation = build_label_separation(
        main_trajectories,
        features=[
            "d01_word_edit",
            "d12_word_edit",
            "d02_word_edit",
            "trajectory_length",
            "stabilization_ratio",
            "round_1_critique_words",
            "round_2_critique_words",
        ],
        source_name="main_trajectory",
    )

    stochastic_separation = (
        build_label_separation(
            stochastic_rows,
            features=[
                "mean_pairwise_word_edit",
                "mean_pairwise_jaccard_distance",
                "mean_sample_words",
            ],
            source_name="stochastic_diversity",
        )
    )

    ablation_separation = (
        build_label_separation(
            ablation_rows,
            features=[
                "main_d01",
                "main_d12",
                "main_d02",
                "main_trajectory_length",
                "no_critique_d01",
                "alternative_d01",
                "alternative_d12",
                "alternative_d02",
                "third_d23",
                "stochastic_mean_pairwise_edit",
            ],
            source_name="auxiliary_ablation",
        )
    )

    label_separation = (
        main_separation
        + stochastic_separation
        + ablation_separation
    )

    write_csv(
        OUT
        / "preliminary_label_separation.csv",
        label_separation,
    )

    # ------------------------------------------------------------
    # Continuity audit
    # ------------------------------------------------------------
    continuity_rows = []

    for row in (
        main_trajectories
        + alternative_trajectories
    ):
        if not row.get(
            "dependency_continuity_ok"
        ):
            continuity_rows.append({
                "model_key": row[
                    "model_key"
                ],
                "experiment": row[
                    "experiment"
                ],
                "example_id": row[
                    "example_id"
                ],
                "dataset": row["dataset"],
                "task": row["task"],
                "dependency": "round1_to_round2",
            })

    for row in third_rows:
        if not row.get(
            "dependency_continuity_ok"
        ):
            continuity_rows.append({
                "model_key": row[
                    "model_key"
                ],
                "experiment": "third_round",
                "example_id": row[
                    "example_id"
                ],
                "dataset": row["dataset"],
                "task": row["task"],
                "dependency": "round2_to_round3",
            })

    write_csv(
        OUT
        / "trajectory_continuity_mismatches.csv",
        continuity_rows,
        fieldnames=[
            "model_key",
            "experiment",
            "example_id",
            "dataset",
            "task",
            "dependency",
        ],
    )

    # ------------------------------------------------------------
    # Compact paper-ready generation-cost table
    # ------------------------------------------------------------
    paper_cost_rows = []

    for model in MODELS:
        rows = [
            row
            for row in all_call_metrics
            if row["model_key"] == model
        ]

        prompt_tokens = numeric_values(
            rows,
            "prompt_tokens",
        )

        generated_tokens = numeric_values(
            rows,
            "generated_tokens",
        )

        latencies = numeric_values(
            rows,
            "latency_seconds",
        )

        peak_vram = numeric_values(
            rows,
            "peak_vram_gib",
        )

        revision_rows = [
            row
            for row in rows
            if row["json_applicable"]
        ]

        paper_cost_rows.append({
            "model_key": model,
            "calls": len(rows),
            "prompt_tokens_total": sum(
                prompt_tokens
            ),
            "generated_tokens_total": sum(
                generated_tokens
            ),
            "model_inference_hours": (
                sum(latencies) / 3600.0
            ),
            "aggregate_generated_tokens_per_second": (
                sum(generated_tokens)
                / sum(latencies)
                if latencies
                and sum(latencies) > 0
                else ""
            ),
            "median_latency_seconds": (
                median(latencies)
                if latencies
                else ""
            ),
            "p95_latency_seconds": (
                percentile(
                    latencies,
                    0.95,
                )
                if latencies
                else ""
            ),
            "max_peak_vram_gib": (
                max(peak_vram)
                if peak_vram
                else ""
            ),
            "json_parse_rate": (
                sum(
                    row["json_parse_ok"] is True
                    for row in revision_rows
                )
                / len(revision_rows)
                if revision_rows
                else ""
            ),
            "truncation_rate": (
                sum(
                    bool(row["truncated"])
                    for row in rows
                )
                / len(rows)
                if rows
                else ""
            ),
        })

    write_csv(
        OUT
        / "paper_generation_cost_table.csv",
        paper_cost_rows,
    )

    # ------------------------------------------------------------
    # Human-readable audit
    # ------------------------------------------------------------
    total_prompt_tokens = sum(
        value
        for value in numeric_values(
            all_call_metrics,
            "prompt_tokens",
        )
    )

    total_generated_tokens = sum(
        value
        for value in numeric_values(
            all_call_metrics,
            "generated_tokens",
        )
    )

    total_latency_seconds = sum(
        value
        for value in numeric_values(
            all_call_metrics,
            "latency_seconds",
        )
    )

    json_rows = [
        row
        for row in all_call_metrics
        if row["json_applicable"]
    ]

    truncated_rows = [
        row
        for row in all_call_metrics
        if row["truncated"]
    ]

    empty_rows = [
        row
        for row in all_call_metrics
        if not row["output_nonempty"]
    ]

    parse_failures = [
        row
        for row in json_rows
        if row["json_parse_ok"] is False
    ]

    audit_lines = [
        "RIFT GENERATION STATISTICS AUDIT",
        "",
        f"manifest rows: {len(manifest)}",
        f"auxiliary rows: {len(auxiliary)}",
        f"plan rows per model: {len(plan)}",
        f"unique generation calls: {len(all_call_metrics)}",
        f"expected total calls: 23088",
        f"call count matches: {len(all_call_metrics) == 23088}",
        "",
        f"missing calls: {len(missing_rows)}",
        f"unexpected calls: {len(unexpected_rows)}",
        f"duplicate call IDs: {len(duplicate_rows)}",
        f"failure log rows: {sum(row['failure_log_rows'] for row in integrity_rows)}",
        f"empty outputs: {len(empty_rows)}",
        f"truncated outputs: {len(truncated_rows)}",
        f"JSON-applicable calls: {len(json_rows)}",
        f"JSON parse failures: {len(parse_failures)}",
        (
            "JSON parse rate: "
            f"{sum(row['json_parse_ok'] is True for row in json_rows) / len(json_rows):.6f}"
            if json_rows
            else "JSON parse rate: n/a"
        ),
        f"trajectory continuity mismatches: {len(continuity_rows)}",
        "",
        f"main trajectories: {len(main_trajectories)}",
        f"alternative prompt trajectories: {len(alternative_trajectories)}",
        f"third-round trajectories: {len(third_rows)}",
        f"stochastic groups: {len(stochastic_rows)}",
        f"auxiliary ablation rows: {len(ablation_rows)}",
        "",
        f"total prompt tokens: {int(total_prompt_tokens)}",
        f"total generated tokens: {int(total_generated_tokens)}",
        f"sum of model inference hours: {total_latency_seconds / 3600.0:.3f}",
        "",
        "MODEL INTEGRITY",
    ]

    for row in integrity_rows:
        audit_lines.append(
            f"{row['model_key']}: "
            f"unique={row['unique_call_rows']}/"
            f"{row['expected_calls']}, "
            f"missing={row['missing_calls']}, "
            f"unexpected={row['unexpected_calls']}, "
            f"failures={row['failure_log_rows']}, "
            f"complete={row['complete']}"
        )

    (OUT / "generation_statistics_audit.txt").write_text(
        "\n".join(audit_lines) + "\n",
        encoding="utf-8",
    )

    print()
    print("=== RIFT GENERATION STATISTICS COMPLETE ===")
    print(
        f"Calls:             {len(all_call_metrics)}/23088"
    )
    print(
        f"Missing:           {len(missing_rows)}"
    )
    print(
        f"Unexpected:        {len(unexpected_rows)}"
    )
    print(
        f"Duplicate IDs:     {len(duplicate_rows)}"
    )
    print(
        f"Empty outputs:     {len(empty_rows)}"
    )
    print(
        f"Truncated outputs: {len(truncated_rows)}"
    )
    print(
        f"JSON failures:     {len(parse_failures)}"
    )
    print(
        f"Continuity errors: {len(continuity_rows)}"
    )
    print(
        f"Main trajectories: {len(main_trajectories)}"
    )
    print(
        f"Output directory:  {OUT}"
    )


if __name__ == "__main__":
    main()
