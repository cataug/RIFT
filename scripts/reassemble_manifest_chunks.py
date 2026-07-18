#!/usr/bin/env python3

import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path("/home/tahiti/RIFT")
CHUNKS = ROOT / "data/manifests/chunks"
MANIFEST = CHUNKS / "chunk_manifest.json"
OUTPUT = ROOT / "data/manifests/reassembled"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def copy_stream(source, destination) -> None:
    shutil.copyfileobj(
        source,
        destination,
        length=8 * 1024 * 1024,
    )


def main() -> None:
    manifest = json.loads(
        MANIFEST.read_text(encoding="utf-8")
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for entry in manifest["files"]:
        original_name = Path(entry["original_path"]).name
        destination = OUTPUT / original_name

        print()
        print("Reassembling:", destination)

        with destination.open("wb") as output_handle:
            for index, part_info in enumerate(entry["parts"]):
                part = ROOT / part_info["path"]

                with part.open("rb") as input_handle:
                    if (
                        entry["format"] == "csv"
                        and index > 0
                        and entry.get("csv_header_repeated")
                    ):
                        # Пропускаем повторный CSV-заголовок.
                        input_handle.readline()

                    copy_stream(
                        input_handle,
                        output_handle,
                    )

        actual_size = destination.stat().st_size
        actual_hash = sha256_file(destination)

        size_ok = (
            actual_size == entry["original_size_bytes"]
        )
        hash_ok = (
            actual_hash == entry["original_sha256"]
        )

        print(
            f"  size: {actual_size} "
            f"({'OK' if size_ok else 'MISMATCH'})"
        )
        print(
            f"  sha256: "
            f"{'OK' if hash_ok else 'MISMATCH'}"
        )

        if not size_ok or not hash_ok:
            raise RuntimeError(
                f"Reassembly verification failed: {destination}"
            )

    print()
    print("All files reassembled and verified:", OUTPUT)


if __name__ == "__main__":
    main()
