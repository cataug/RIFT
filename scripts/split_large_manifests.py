#!/usr/bin/env python3

import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path("/home/tahiti/RIFT")

SOURCES = [
    ROOT / "data/manifests/halueval_full.csv",
    ROOT / "data/manifests/halueval_full.jsonl",
    ROOT / "data/manifests/ragtruth_full.csv",
    ROOT / "data/manifests/ragtruth_full.jsonl",
]

OUTPUT_ROOT = ROOT / "data/manifests/chunks"

# Заметно ниже лимита GitHub в 100 MiB.
TARGET_SIZE = 80 * 1024 * 1024
SAFETY_LIMIT = 95 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def finish_part(
    output_handle,
    output_path: Path,
    record_count: int,
) -> dict:
    output_handle.flush()
    output_handle.close()

    size = output_path.stat().st_size

    if size > SAFETY_LIMIT:
        raise RuntimeError(
            f"Part exceeds safety limit: "
            f"{output_path} = {size / 1024 / 1024:.2f} MiB"
        )

    print(
        f"  {output_path.relative_to(ROOT)} "
        f"{size / 1024 / 1024:8.2f} MiB "
        f"records={record_count}"
    )

    return {
        "path": str(output_path.relative_to(ROOT)),
        "size_bytes": size,
        "sha256": sha256_file(output_path),
        "records": record_count,
    }


def split_csv(source: Path, output_dir: Path) -> list[dict]:
    parts = []

    with source.open("rb") as input_handle:
        header = input_handle.readline()

        if not header:
            raise RuntimeError(f"CSV has no header: {source}")

        part_number = 1
        output_path = output_dir / f"part_{part_number:04d}.csv"
        output_handle = output_path.open("wb")
        output_handle.write(header)

        current_size = len(header)
        record_count = 0

        for line in input_handle:
            if len(header) + len(line) > SAFETY_LIMIT:
                raise RuntimeError(
                    f"Single CSV row is too large in {source}"
                )

            if (
                current_size + len(line) > TARGET_SIZE
                and record_count > 0
            ):
                parts.append(
                    finish_part(
                        output_handle,
                        output_path,
                        record_count,
                    )
                )

                part_number += 1
                output_path = (
                    output_dir /
                    f"part_{part_number:04d}.csv"
                )
                output_handle = output_path.open("wb")
                output_handle.write(header)

                current_size = len(header)
                record_count = 0

            output_handle.write(line)
            current_size += len(line)
            record_count += 1

        parts.append(
            finish_part(
                output_handle,
                output_path,
                record_count,
            )
        )

    return parts


def split_jsonl(source: Path, output_dir: Path) -> list[dict]:
    parts = []

    with source.open("rb") as input_handle:
        part_number = 1
        output_path = output_dir / f"part_{part_number:04d}.jsonl"
        output_handle = output_path.open("wb")

        current_size = 0
        record_count = 0

        for line in input_handle:
            if len(line) > SAFETY_LIMIT:
                raise RuntimeError(
                    f"Single JSONL record is too large in {source}"
                )

            if (
                current_size + len(line) > TARGET_SIZE
                and record_count > 0
            ):
                parts.append(
                    finish_part(
                        output_handle,
                        output_path,
                        record_count,
                    )
                )

                part_number += 1
                output_path = (
                    output_dir /
                    f"part_{part_number:04d}.jsonl"
                )
                output_handle = output_path.open("wb")

                current_size = 0
                record_count = 0

            output_handle.write(line)
            current_size += len(line)
            record_count += 1

        parts.append(
            finish_part(
                output_handle,
                output_path,
                record_count,
            )
        )

    return parts


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    manifest = {
        "format_version": 1,
        "target_part_size_bytes": TARGET_SIZE,
        "files": [],
    }

    for source in SOURCES:
        if not source.is_file():
            raise FileNotFoundError(source)

        kind = source.suffix.lower().lstrip(".")
        directory_name = source.name.replace(".", "_")
        output_dir = OUTPUT_ROOT / directory_name

        if output_dir.exists():
            shutil.rmtree(output_dir)

        output_dir.mkdir(parents=True)

        original_size = source.stat().st_size
        original_sha256 = sha256_file(source)

        print()
        print("=" * 80)
        print(
            f"Splitting {source.relative_to(ROOT)} "
            f"({original_size / 1024 / 1024:.2f} MiB)"
        )
        print("=" * 80)

        if kind == "csv":
            parts = split_csv(source, output_dir)
            repeated_header = True
        elif kind == "jsonl":
            parts = split_jsonl(source, output_dir)
            repeated_header = False
        else:
            raise RuntimeError(
                f"Unsupported format: {source}"
            )

        manifest["files"].append({
            "original_path": str(source.relative_to(ROOT)),
            "format": kind,
            "original_size_bytes": original_size,
            "original_sha256": original_sha256,
            "csv_header_repeated": repeated_header,
            "part_count": len(parts),
            "parts": parts,
        })

    manifest_path = OUTPUT_ROOT / "chunk_manifest.json"

    manifest_path.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 80)
    print("SPLITTING COMPLETE")
    print("=" * 80)
    print("Manifest:", manifest_path)

    for entry in manifest["files"]:
        print(
            f"{entry['original_path']}: "
            f"{entry['part_count']} parts"
        )


if __name__ == "__main__":
    main()
