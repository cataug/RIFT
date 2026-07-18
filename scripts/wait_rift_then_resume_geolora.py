from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any


ROOT = Path("/home/tahiti/RIFT")
PLAN_PATH = ROOT / "data" / "experiment_plan" / "generation_jobs.jsonl"
OUTPUT_ROOT = ROOT / "outputs" / "generations"

MODELS = [
    "qwen3_8b",
    "mistral_7b",
    "gemma3_12b",
]

GEOLORA_LAUNCHER_PID = 2049191
POLL_SECONDS = 15
MIN_FREE_VRAM_MIB = 35000


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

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


def process_exists(pid: int) -> bool:
    return Path(f"/proc/{pid}").exists()


def process_state(pid: int) -> str:
    status_path = Path(f"/proc/{pid}/status")

    if not status_path.is_file():
        return "missing"

    for line in status_path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines():
        if line.startswith("State:"):
            return line.split(":", 1)[1].strip()

    return "unknown"


def capture_process(pid: int) -> tuple[list[str], str, dict[str, str]]:
    proc = Path(f"/proc/{pid}")

    if not proc.exists():
        return [], "/home/tahiti/GeoLoRA", dict(os.environ)

    raw_cmdline = (proc / "cmdline").read_bytes()
    command = [
        part.decode("utf-8", errors="replace")
        for part in raw_cmdline.split(b"\0")
        if part
    ]

    try:
        cwd = os.readlink(proc / "cwd")
    except OSError:
        cwd = "/home/tahiti/GeoLoRA"

    environment = dict(os.environ)

    try:
        raw_environment = (proc / "environ").read_bytes()

        for item in raw_environment.split(b"\0"):
            if not item or b"=" not in item:
                continue

            key, value = item.split(b"=", 1)
            environment[
                key.decode("utf-8", errors="replace")
            ] = value.decode("utf-8", errors="replace")
    except OSError:
        pass

    return command, cwd, environment


def planned_calls_per_model() -> int:
    jobs = read_jsonl(PLAN_PATH)

    return sum(
        int(row.get("planned_calls", 0))
        for row in jobs
    )


def completed_calls(model: str) -> int:
    path = OUTPUT_ROOT / model / "calls.jsonl"
    rows = read_jsonl(path)

    unique_ids = {
        str(row.get("call_id"))
        for row in rows
        if row.get("call_id")
    }

    return len(unique_ids)


def get_free_vram_mib() -> int:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        return 0

    first_line = result.stdout.strip().splitlines()

    if not first_line:
        return 0

    try:
        return int(first_line[0].strip())
    except ValueError:
        return 0


def show_gpu_processes() -> str:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    text = result.stdout.strip()
    return text if text else "GPU compute processes: none"


def main() -> None:
    planned = planned_calls_per_model()

    if planned <= 0:
        raise RuntimeError(
            f"Generation plan is missing or empty: {PLAN_PATH}"
        )

    print("=== GEOLORA LAUNCHER SNAPSHOT ===", flush=True)
    print(
        f"PID={GEOLORA_LAUNCHER_PID} "
        f"state={process_state(GEOLORA_LAUNCHER_PID)}",
        flush=True,
    )

    command, cwd, environment = capture_process(
        GEOLORA_LAUNCHER_PID
    )

    if command:
        print("Command:", " ".join(command), flush=True)
        print("Working directory:", cwd, flush=True)
    else:
        print(
            "[WARN] GeoLoRA launcher is already absent; "
            "automatic restart command could not be captured.",
            flush=True,
        )

    expected_total = planned * len(MODELS)

    print()
    print("=== WAITING FOR RIFT ===", flush=True)
    print(
        f"Expected: {planned} calls per model, "
        f"{expected_total} total",
        flush=True,
    )

    while True:
        counts = {
            model: completed_calls(model)
            for model in MODELS
        }

        total = sum(counts.values())

        print(
            "[RIFT] "
            f"qwen={counts['qwen3_8b']}/{planned} "
            f"mistral={counts['mistral_7b']}/{planned} "
            f"gemma={counts['gemma3_12b']}/{planned} "
            f"total={total}/{expected_total}",
            flush=True,
        )

        if all(
            counts[model] >= planned
            for model in MODELS
        ):
            break

        time.sleep(POLL_SECONDS)

    print()
    print("=== RIFT COMPLETE ===", flush=True)

    while True:
        free_vram = get_free_vram_mib()

        print(
            f"[GPU] free_vram={free_vram} MiB; "
            f"required={MIN_FREE_VRAM_MIB} MiB",
            flush=True,
        )

        if free_vram >= MIN_FREE_VRAM_MIB:
            break

        print(show_gpu_processes(), flush=True)
        time.sleep(5)

    print()
    print("=== RESUMING GEOLORA ===", flush=True)

    if process_exists(GEOLORA_LAUNCHER_PID):
        print(
            f"Sending SIGCONT to PID {GEOLORA_LAUNCHER_PID}",
            flush=True,
        )

        os.kill(GEOLORA_LAUNCHER_PID, signal.SIGCONT)

        survived = True

        for _ in range(15):
            time.sleep(2)

            if not process_exists(GEOLORA_LAUNCHER_PID):
                survived = False
                break

            state = process_state(GEOLORA_LAUNCHER_PID)
            print(
                f"[GEOLORA] PID={GEOLORA_LAUNCHER_PID} "
                f"state={state}",
                flush=True,
            )

        if survived and process_exists(GEOLORA_LAUNCHER_PID):
            print(
                "[OK] Existing GeoLoRA launcher resumed successfully.",
                flush=True,
            )
            return

        print(
            "[WARN] Existing launcher exited after SIGCONT, "
            "probably because Ctrl+C was pending.",
            flush=True,
        )

    if not command:
        print(
            "[ERROR] GeoLoRA launcher is absent and its command "
            "was not captured. Restart it manually.",
            flush=True,
        )
        return

    print()
    print("=== RESTARTING GEOLORA FROM CAPTURED COMMAND ===", flush=True)
    print("Working directory:", cwd, flush=True)
    print("Command:", " ".join(command), flush=True)

    environment["PYTHONUNBUFFERED"] = "1"
    environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    environment["CUDA_VISIBLE_DEVICES"] = "0"
    environment["CUDA_MODULE_LOADING"] = "LAZY"
    environment["TOKENIZERS_PARALLELISM"] = "false"
    environment["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    result = subprocess.run(
        command,
        cwd=cwd,
        env=environment,
        check=False,
    )

    print(
        f"[GEOLORA EXITED] return_code={result.returncode}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "\n[STOPPED] Watcher interrupted; "
            "RIFT and GeoLoRA processes were not terminated.",
            flush=True,
        )
