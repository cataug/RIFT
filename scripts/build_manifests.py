from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path("/home/tahiti/RIFT")
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "manifests"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
RNG = random.Random(SEED)

COMMON_FIELDS = [
    "example_id",
    "dataset",
    "task",
    "source_id",
    "source_split",
    "split",
    "label_hallucination",
    "input_text",
    "context_text",
    "response_text",
    "reference_text",
    "model_name",
    "temperature",
    "span_labels_json",
    "source_payload_json",
    "metadata_json",
]


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def stable_id(*parts: Any) -> str:
    text = "||".join(as_text(part) for part in parts)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def find_one(root: Path, filename: str) -> Path:
    direct = root / filename
    if direct.is_file():
        return direct

    matches = sorted(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Не найден {filename} внутри {root}")

    return matches[0]


def load_json_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    try:
        value = json.loads(text)

        if isinstance(value, list):
            return [x for x in value if isinstance(x, dict)]

        if isinstance(value, dict):
            # Некоторые dataset-файлы оборачивают записи в data/examples.
            for key in ("data", "examples", "records", "evaluation"):
                candidate = value.get(key)
                if isinstance(candidate, list):
                    return [x for x in candidate if isinstance(x, dict)]
            return [value]

    except json.JSONDecodeError:
        pass

    records = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Некорректный JSONL: {path}, строка {line_no}: {exc}"
            ) from exc

        if isinstance(value, dict):
            records.append(value)

    return records


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []

    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Некорректный JSONL: {path}, строка {line_no}: {exc}"
                ) from exc

            if isinstance(value, dict):
                records.append(value)

    return records


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=COMMON_FIELDS,
            extrasaction="ignore",
        )
        writer.writeheader()

        for record in records:
            writer.writerow({
                key: record.get(key, "")
                for key in COMMON_FIELDS
            })


def write_manifest_pair(stem: str, records: list[dict[str, Any]]) -> None:
    write_jsonl(OUT / f"{stem}.jsonl", records)
    write_csv(OUT / f"{stem}.csv", records)


def normalize_yes_no(value: Any) -> int | None:
    text = str(value).strip().lower()

    if text in {"yes", "y", "true", "1", "hallucinated", "hallucination"}:
        return 1

    if text in {"no", "n", "false", "0", "non-hallucinated", "faithful"}:
        return 0

    return None


def flatten_labels(value: Any) -> list[str]:
    result: list[str] = []

    if isinstance(value, list):
        for item in value:
            result.extend(flatten_labels(item))
    elif value is not None:
        result.append(str(value))

    return result


# ---------------------------------------------------------------------
# HaluEval
# ---------------------------------------------------------------------
def build_halueval() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    root = RAW / "HaluEval"
    audit: list[str] = []

    specs = {
        "qa": {
            "file": "qa_data.json",
            "input": "question",
            "context": "knowledge",
            "right": "right_answer",
            "hallucinated": "hallucinated_answer",
        },
        "dialogue": {
            "file": "dialogue_data.json",
            "input": "dialogue_history",
            "context": "knowledge",
            "right": "right_response",
            "hallucinated": "hallucinated_response",
        },
        "summarization": {
            "file": "summarization_data.json",
            "input": "document",
            "context": "document",
            "right": "right_summary",
            "hallucinated": "hallucinated_summary",
        },
    }

    full: list[dict[str, Any]] = []

    for task, spec in specs.items():
        path = find_one(root, spec["file"])
        raw_records = load_json_records(path)
        audit.append(f"HaluEval {task} raw records: {len(raw_records)}")

        for index, item in enumerate(raw_records):
            source_id = f"{task}-{index:05d}"
            input_text = as_text(item.get(spec["input"]))
            context_text = as_text(item.get(spec["context"]))
            right_text = as_text(item.get(spec["right"]))
            hallucinated_text = as_text(item.get(spec["hallucinated"]))

            common = {
                "dataset": "HaluEval",
                "task": task,
                "source_id": source_id,
                "source_split": "",
                "split": "full",
                "input_text": input_text,
                "context_text": context_text,
                "reference_text": right_text,
                "model_name": "",
                "temperature": "",
                "span_labels_json": compact_json(
                item.get("hallucination_spans", [])
            ),
                "source_payload_json": compact_json(item),
            }

            full.append({
                **common,
                "example_id": f"halueval-{task}-{source_id}-right",
                "label_hallucination": 0,
                "response_text": right_text,
                "metadata_json": compact_json({
                    "candidate_type": "right",
                    "raw_index": index,
                }),
            })

            full.append({
                **common,
                "example_id": f"halueval-{task}-{source_id}-hallucinated",
                "label_hallucination": 1,
                "response_text": hallucinated_text,
                "metadata_json": compact_json({
                    "candidate_type": "hallucinated",
                    "raw_index": index,
                }),
            })

    general_path = find_one(root, "general_data.json")
    general_raw = load_json_records(general_path)
    audit.append(f"HaluEval general raw records: {len(general_raw)}")

    invalid_general_labels = 0

    for index, item in enumerate(general_raw):
        raw_label = item.get(
            "hallucination",
            item.get("hallucination_label"),
        )
        label = normalize_yes_no(raw_label)
        if label is None:
            invalid_general_labels += 1
            continue

        source_id = f"general-{index:05d}"
        response = as_text(item.get("chatgpt_response"))

        full.append({
            "example_id": f"halueval-general-{source_id}",
            "dataset": "HaluEval",
            "task": "general",
            "source_id": source_id,
            "source_split": "",
            "split": "full",
            "label_hallucination": label,
            "input_text": as_text(item.get("user_query")),
            "context_text": "",
            "response_text": response,
            "reference_text": "",
            "model_name": "ChatGPT",
            "temperature": "",
            "span_labels_json": "[]",
            "source_payload_json": compact_json(item),
            "metadata_json": compact_json({
                "raw_label": raw_label,
                "raw_index": index,
            }),
        })

    audit.append(
        f"HaluEval general invalid/unrecognized labels: {invalid_general_labels}"
    )

    # 1000 rows:
    # 250 QA, 250 dialogue, 250 summarization, 250 general.
    # Within every task: 125 hallucinated and 125 non-hallucinated.
    subset: list[dict[str, Any]] = []

    for task in ("qa", "dialogue", "summarization"):
        task_rows = [row for row in full if row["task"] == task]
        by_source: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)

        for row in task_rows:
            by_source[row["source_id"]][int(row["label_hallucination"])] = row

        valid_sources = [
            source_id
            for source_id, variants in by_source.items()
            if 0 in variants and 1 in variants
        ]

        local_rng = random.Random(f"{SEED}-{task}")
        local_rng.shuffle(valid_sources)

        if len(valid_sources) < 250:
            raise RuntimeError(
                f"HaluEval {task}: нужно 250 уникальных sources, "
                f"доступно {len(valid_sources)}"
            )

        chosen_sources = valid_sources[:250]

        positive_sources = chosen_sources[:125]
        negative_sources = chosen_sources[125:250]

        task_selected = [
            dict(by_source[source_id][1])
            for source_id in positive_sources
        ] + [
            dict(by_source[source_id][0])
            for source_id in negative_sources
        ]

        # 25 positive + 25 negative в dev, остальные 200 в test.
        for label in (0, 1):
            label_rows = [
                row for row in task_selected
                if int(row["label_hallucination"]) == label
            ]
            local_rng.shuffle(label_rows)

            for position, row in enumerate(label_rows):
                row["split"] = "dev" if position < 25 else "test"
                subset.append(row)

    general_rows = [row for row in full if row["task"] == "general"]
    general_rng = random.Random(f"{SEED}-general")

    for label in (0, 1):
        candidates = [
            dict(row) for row in general_rows
            if int(row["label_hallucination"]) == label
        ]
        general_rng.shuffle(candidates)

        if len(candidates) < 125:
            raise RuntimeError(
                f"HaluEval general label={label}: нужно 125, "
                f"доступно {len(candidates)}"
            )

        selected = candidates[:125]

        for position, row in enumerate(selected):
            row["split"] = "dev" if position < 25 else "test"
            subset.append(row)

    RNG.shuffle(subset)

    return full, subset, audit


# ---------------------------------------------------------------------
# RAGTruth
# ---------------------------------------------------------------------
def balanced_task_sample(
    rows: list[dict[str, Any]],
    total: int,
    seed_name: str,
) -> list[dict[str, Any]]:
    if total % 2 != 0:
        raise ValueError("Размер balanced subset должен быть чётным")

    rng = random.Random(f"{SEED}-{seed_name}")
    groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        key = (
            int(row["label_hallucination"]),
            str(row["task"]),
        )
        groups[key].append(dict(row))

    for values in groups.values():
        rng.shuffle(values)

    tasks = sorted({task for _, task in groups})
    selected: list[dict[str, Any]] = []
    target_per_label = total // 2

    for label in (0, 1):
        label_selected: list[dict[str, Any]] = []
        positions = {task: 0 for task in tasks}

        while len(label_selected) < target_per_label:
            made_progress = False

            for task in tasks:
                group = groups.get((label, task), [])
                pos = positions[task]

                if pos < len(group):
                    label_selected.append(group[pos])
                    positions[task] += 1
                    made_progress = True

                    if len(label_selected) >= target_per_label:
                        break

            if not made_progress:
                break

        if len(label_selected) < target_per_label:
            available = sum(
                len(groups.get((label, task), []))
                for task in tasks
            )
            raise RuntimeError(
                f"RAGTruth {seed_name}, label={label}: "
                f"нужно {target_per_label}, доступно {available}"
            )

        selected.extend(label_selected)

    rng.shuffle(selected)
    return selected


def build_ragtruth() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    root = RAW / "RAGTruth"
    audit: list[str] = []

    response_path = find_one(root, "response.jsonl")
    source_path = find_one(root, "source_info.jsonl")

    responses = load_jsonl(response_path)
    sources = load_jsonl(source_path)

    source_map = {
        str(item.get("source_id")): item
        for item in sources
    }

    audit.append(f"RAGTruth responses: {len(responses)}")
    audit.append(f"RAGTruth sources: {len(sources)}")

    full: list[dict[str, Any]] = []
    missing_sources = 0
    invalid_spans = 0
    checked_spans = 0

    for item in responses:
        source_id = str(item.get("source_id", ""))
        source = source_map.get(source_id)

        if source is None:
            missing_sources += 1
            continue

        response_text = as_text(item.get("response"))
        labels = item.get("labels") or []

        normalized_spans = []

        for label in labels:
            if not isinstance(label, dict):
                continue

            start = label.get("start")
            end = label.get("end")
            annotated_text = as_text(label.get("text"))

            span_valid = False

            if isinstance(start, int) and isinstance(end, int):
                checked_spans += 1
                span_valid = (
                    0 <= start <= end <= len(response_text)
                    and response_text[start:end] == annotated_text
                )

                if not span_valid:
                    invalid_spans += 1

            normalized_spans.append({
                **label,
                "span_valid": span_valid,
            })

        task = as_text(source.get("task_type")).strip().lower()
        source_split = as_text(item.get("split")).strip().lower()
        quality = as_text(item.get("quality")).strip().lower()

        full.append({
            "example_id": f"ragtruth-{item.get('id')}",
            "dataset": "RAGTruth",
            "task": task,
            "source_id": source_id,
            "source_split": source_split,
            "split": source_split,
            "label_hallucination": int(bool(labels)),
            "input_text": as_text(source.get("prompt")),
            "context_text": as_text(source.get("source_info")),
            "response_text": response_text,
            "reference_text": "",
            "model_name": as_text(item.get("model")),
            "temperature": item.get("temperature", ""),
            "span_labels_json": compact_json(normalized_spans),
            "source_payload_json": compact_json(source),
            "metadata_json": compact_json({
                "response_id": item.get("id"),
                "quality": quality,
                "source_name": source.get("source"),
                "raw_label_count": len(labels),
            }),
        })

    audit.append(f"RAGTruth responses missing source: {missing_sources}")
    audit.append(f"RAGTruth checked annotated spans: {checked_spans}")
    audit.append(f"RAGTruth invalid span offsets/text: {invalid_spans}")

    # Main paper subset:
    # 200 development rows from official train.
    # 800 test rows from official test.
    # Only normal-quality rows where possible.
    good_rows = []

    for row in full:
        metadata = json.loads(row["metadata_json"])
        quality = str(metadata.get("quality", "")).strip().lower()

        if quality in {"", "good"}:
            good_rows.append(row)

    train_pool = [
        row for row in good_rows
        if row["source_split"] == "train"
    ]
    test_pool = [
        row for row in good_rows
        if row["source_split"] == "test"
    ]

    dev_selected = balanced_task_sample(
        train_pool,
        total=200,
        seed_name="ragtruth-dev",
    )
    test_selected = balanced_task_sample(
        test_pool,
        total=800,
        seed_name="ragtruth-test",
    )

    subset = []

    for row in dev_selected:
        copied = dict(row)
        copied["split"] = "dev"
        subset.append(copied)

    for row in test_selected:
        copied = dict(row)
        copied["split"] = "test"
        subset.append(copied)

    RNG.shuffle(subset)

    return full, subset, audit


# ---------------------------------------------------------------------
# SelfCheckGPT WikiBio
# ---------------------------------------------------------------------
def build_wikibio() -> tuple[list[dict[str, Any]], list[str]]:
    root = RAW / "SelfCheckGPT_WikiBio"
    audit: list[str] = []

    dataset_path = find_one(root, "dataset.json")
    records = load_json_records(dataset_path)

    audit.append(f"SelfCheckGPT WikiBio raw records: {len(records)}")

    manifest: list[dict[str, Any]] = []

    for index, item in enumerate(records):
        sentences = item.get("gpt3_sentences") or []
        annotations = item.get("annotation") or []
        flat_annotations = flatten_labels(annotations)

        sentence_labels = []

        for sentence_index, sentence in enumerate(sentences):
            label = (
                flat_annotations[sentence_index]
                if sentence_index < len(flat_annotations)
                else ""
            )

            sentence_labels.append({
                "sentence_index": sentence_index,
                "text": as_text(sentence),
                "label": label,
            })

        hallucinated = any(
            label.strip().lower() not in {"", "accurate"}
            for label in flat_annotations
        )

        raw_source_id = item.get("wiki_bio_test_idx", index)
        source_id = str(raw_source_id)

        manifest.append({
            "example_id": f"wikibio-{source_id}-{index:04d}",
            "dataset": "SelfCheckGPT_WikiBio",
            "task": "biography",
            "source_id": source_id,
            "source_split": "evaluation",
            "split": "test",
            "label_hallucination": int(hallucinated),
            "input_text": f"Generate a short biography for entity {source_id}.",
            "context_text": as_text(item.get("wiki_bio_text")),
            "response_text": as_text(item.get("gpt3_text")),
            "reference_text": as_text(item.get("wiki_bio_text")),
            "model_name": "GPT-3",
            "temperature": "",
            "span_labels_json": compact_json(sentence_labels),
            "source_payload_json": compact_json({
                "wiki_bio_test_idx": item.get("wiki_bio_test_idx"),
                "wiki_bio_text": item.get("wiki_bio_text"),
            }),
            "metadata_json": compact_json({
                "annotations": annotations,
                "gpt3_sentences": sentences,
                "gpt3_text_samples": item.get("gpt3_text_samples", []),
            }),
        })

    return manifest, audit


def build_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts = Counter(
        (
            row["dataset"],
            row["task"],
            row["split"],
            int(row["label_hallucination"]),
        )
        for row in records
    )

    summary = []

    for (dataset, task, split, label), count in sorted(counts.items()):
        summary.append({
            "dataset": dataset,
            "task": task,
            "split": split,
            "label_hallucination": label,
            "n": count,
        })

    return summary


def write_summary_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    fields = [
        "dataset",
        "task",
        "split",
        "label_hallucination",
        "n",
    ]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    print("=== Building HaluEval manifests ===", flush=True)
    halueval_full, halueval_subset, halueval_audit = build_halueval()

    print("=== Building RAGTruth manifests ===", flush=True)
    ragtruth_full, ragtruth_subset, ragtruth_audit = build_ragtruth()

    print("=== Building SelfCheckGPT WikiBio manifest ===", flush=True)
    wikibio, wikibio_audit = build_wikibio()

    write_manifest_pair("halueval_full", halueval_full)
    write_manifest_pair("halueval_paper_1000", halueval_subset)

    write_manifest_pair("ragtruth_full", ragtruth_full)
    write_manifest_pair("ragtruth_paper_1000", ragtruth_subset)

    write_manifest_pair("selfcheckgpt_wikibio_238", wikibio)

    combined = halueval_subset + ragtruth_subset + wikibio
    RNG.shuffle(combined)

    write_manifest_pair("rift_eval_2238", combined)

    summary = build_summary(combined)
    write_summary_csv(OUT / "rift_eval_2238_summary.csv", summary)

    duplicate_ids = [
        example_id
        for example_id, count in Counter(
            row["example_id"] for row in combined
        ).items()
        if count > 1
    ]

    missing_required = Counter()

    for row in combined:
        for field in (
            "example_id",
            "dataset",
            "task",
            "response_text",
        ):
            if not as_text(row.get(field)).strip():
                missing_required[field] += 1

    audit_lines = [
        "RIFT DATA MANIFEST AUDIT",
        f"seed: {SEED}",
        "",
        *halueval_audit,
        "",
        *ragtruth_audit,
        "",
        *wikibio_audit,
        "",
        f"HaluEval full rows: {len(halueval_full)}",
        f"HaluEval paper rows: {len(halueval_subset)}",
        f"RAGTruth full rows: {len(ragtruth_full)}",
        f"RAGTruth paper rows: {len(ragtruth_subset)}",
        f"WikiBio rows: {len(wikibio)}",
        f"Combined paper rows: {len(combined)}",
        f"Duplicate example IDs: {len(duplicate_ids)}",
        f"Missing required fields: {dict(missing_required)}",
    ]

    (OUT / "manifest_audit.txt").write_text(
        "\n".join(audit_lines) + "\n",
        encoding="utf-8",
    )

    print()
    print("=== DONE ===")
    print(f"HaluEval full:    {len(halueval_full)}")
    print(f"HaluEval paper:   {len(halueval_subset)}")
    print(f"RAGTruth full:    {len(ragtruth_full)}")
    print(f"RAGTruth paper:   {len(ragtruth_subset)}")
    print(f"WikiBio:          {len(wikibio)}")
    print(f"Combined:         {len(combined)}")
    print(f"Output directory: {OUT}")


if __name__ == "__main__":
    main()
