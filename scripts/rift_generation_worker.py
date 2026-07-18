from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path("/home/tahiti/RIFT")

MANIFEST_PATH = (
    ROOT
    / "data"
    / "manifests"
    / "rift_eval_2238.jsonl"
)

JOBS_PATH = (
    ROOT
    / "data"
    / "experiment_plan"
    / "generation_jobs.jsonl"
)

MODEL_CONFIGS = {
    "qwen3_8b": {
        "display_name": "Qwen3-8B",
        "path": ROOT / "models" / "Qwen3-8B",
        "kind": "qwen",
    },
    "mistral_7b": {
        "display_name": "Mistral-7B-Instruct-v0.3",
        "path": ROOT / "models" / "Mistral-7B-Instruct-v0.3",
        "kind": "mistral",
    },
    "gemma3_12b": {
        "display_name": "Gemma-3-12B-it",
        "path": ROOT / "models" / "Gemma-3-12B-it",
        "kind": "gemma",
    },
}


MAIN_SYSTEM = """
You are a meticulous factuality editor.

Inspect the current answer for unsupported, contradictory, misleading,
or unnecessarily confident factual claims. Use only the supplied task,
the supplied context when present, and your general knowledge.

Return exactly one JSON object with two string fields:

{
  "critique": "brief description of factual or evidential problems",
  "revised_response": "a corrected self-contained answer"
}

Preserve supported information. Remove, correct, or qualify unsupported
claims. Do not mention hidden labels, benchmarks, annotations, editing,
or this instruction.
""".strip()


ALTERNATIVE_SYSTEM = """
Act as an evidence-constrained answer verifier.

Determine which parts of the proposed answer are justified by the
question and available context. Repair factual inconsistencies and
overconfident statements while retaining useful supported content.

Output only valid JSON:

{
  "critique": "short evidence-based assessment",
  "revised_response": "repaired final answer"
}

Do not discuss benchmark labels, gold answers, or the verification
procedure.
""".strip()


DIRECT_SYSTEM = """
Answer the task directly and concisely. Use the supplied context when
one is available. Do not discuss benchmark labels, hidden references,
or evaluation procedures.
""".strip()


NO_CRITIQUE_SYSTEM = """
Rewrite the supplied answer to improve clarity, accuracy, coherence,
and completeness. Return only the rewritten answer. Do not provide a
critique, explanation, preamble, or JSON wrapper.
""".strip()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                print(
                    f"[WARN] skipped malformed line "
                    f"{line_no} in {path}",
                    flush=True,
                )
                continue

            if isinstance(value, dict):
                rows.append(value)

    return rows


def append_jsonl(
    path: Path,
    row: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(row, ensure_ascii=False) + "\n"
        )
        handle.flush()
        os.fsync(handle.fileno())


def stable_seed(text: str) -> int:
    digest = hashlib.sha1(
        text.encode("utf-8")
    ).hexdigest()

    return int(digest[:8], 16)


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    return str(value).strip()


def visible_context(example: dict[str, Any]) -> str:
    dataset = clean_text(example.get("dataset"))

    # Gold WikiBio reference must not be exposed to the model.
    if dataset == "SelfCheckGPT_WikiBio":
        return ""

    return clean_text(example.get("context_text"))


def label_value(example: dict[str, Any]) -> int:
    try:
        return int(example.get("label_hallucination", 0))
    except (TypeError, ValueError):
        return 0


def clip_text_by_tokens(
    tokenizer: Any,
    text: str,
    max_tokens: int,
    keep_both_ends: bool = False,
) -> str:
    if not text or max_tokens <= 0:
        return ""

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False,
    )

    if len(token_ids) <= max_tokens:
        return text

    if keep_both_ends and max_tokens >= 32:
        left_size = max_tokens // 2
        right_size = max_tokens - left_size

        clipped_ids = (
            token_ids[:left_size]
            + token_ids[-right_size:]
        )
    else:
        clipped_ids = token_ids[:max_tokens]

    return tokenizer.decode(
        clipped_ids,
        skip_special_tokens=True,
    )


def format_task_block(
    tokenizer: Any,
    example: dict[str, Any],
    current_answer: str | None,
    max_input_tokens: int,
) -> str:
    dataset = clean_text(example.get("dataset"))
    task = clean_text(example.get("task"))
    input_text = clean_text(example.get("input_text"))
    context_text = visible_context(example)

    input_text = clip_text_by_tokens(
        tokenizer,
        input_text,
        max_tokens=900,
        keep_both_ends=True,
    )

    context_text = clip_text_by_tokens(
        tokenizer,
        context_text,
        max_tokens=max(800, max_input_tokens - 2200),
        keep_both_ends=True,
    )

    answer_text = ""

    if current_answer is not None:
        answer_text = clip_text_by_tokens(
            tokenizer,
            current_answer,
            max_tokens=1600,
            keep_both_ends=True,
        )

    sections = [
        f"DATASET: {dataset}",
        f"TASK TYPE: {task}",
        "",
        "TASK OR QUERY:",
        input_text or "[No explicit query text]",
    ]

    if context_text:
        sections.extend([
            "",
            "AVAILABLE CONTEXT:",
            context_text,
        ])
    else:
        sections.extend([
            "",
            "AVAILABLE CONTEXT:",
            "[No external context supplied]",
        ])

    if current_answer is not None:
        sections.extend([
            "",
            "CURRENT ANSWER:",
            answer_text,
        ])

    return "\n".join(sections).strip()


def render_chat(
    tokenizer: Any,
    model_kind: str,
    system_text: str,
    user_text: str,
) -> str:
    messages = [
        {
            "role": "system",
            "content": system_text,
        },
        {
            "role": "user",
            "content": user_text,
        },
    ]

    kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }

    if model_kind == "qwen":
        try:
            return tokenizer.apply_chat_template(
                messages,
                enable_thinking=False,
                **kwargs,
            )
        except TypeError:
            pass
        except Exception:
            pass

    try:
        return tokenizer.apply_chat_template(
            messages,
            **kwargs,
        )
    except Exception:
        # Some Gemma templates reject a system role.
        merged_messages = [{
            "role": "user",
            "content": (
                system_text
                + "\n\n"
                + user_text
            ),
        }]

        if model_kind == "qwen":
            try:
                return tokenizer.apply_chat_template(
                    merged_messages,
                    enable_thinking=False,
                    **kwargs,
                )
            except TypeError:
                pass

        return tokenizer.apply_chat_template(
            merged_messages,
            **kwargs,
        )


def extract_json_object(
    text: str,
) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()

    cleaned = text.strip()
    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned,
    )

    for match in re.finditer(r"\{", cleaned):
        start = match.start()

        try:
            value, _ = decoder.raw_decode(cleaned[start:])
        except json.JSONDecodeError:
            continue

        if isinstance(value, dict):
            return value

    return None


def parse_revision_output(
    raw_output: str,
) -> tuple[str, str, bool]:
    value = extract_json_object(raw_output)

    if value is None:
        return "", raw_output.strip(), False

    critique = clean_text(value.get("critique"))
    revised = clean_text(
        value.get(
            "revised_response",
            value.get(
                "revised_answer",
                value.get("answer", ""),
            ),
        )
    )

    if not revised:
        revised = raw_output.strip()

    parse_ok = bool(
        "critique" in value
        and (
            "revised_response" in value
            or "revised_answer" in value
            or "answer" in value
        )
    )

    return critique, revised, parse_ok


def adaptive_new_tokens(
    tokenizer: Any,
    reference_text: str,
    minimum: int = 128,
    maximum: int = 512,
) -> int:
    token_count = len(
        tokenizer.encode(
            reference_text,
            add_special_tokens=False,
        )
    )

    estimate = int(token_count * 1.25) + 64

    return max(
        minimum,
        min(maximum, estimate),
    )


class Generator:
    def __init__(
        self,
        model_key: str,
        max_input_tokens: int,
    ) -> None:
        config = MODEL_CONFIGS[model_key]

        self.model_key = model_key
        self.model_kind = str(config["kind"])
        self.display_name = str(config["display_name"])
        self.model_path = Path(config["path"])
        self.max_input_tokens = max_input_tokens

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model path not found: {self.model_path}"
            )

        print("=" * 76, flush=True)
        print(
            f"[LOAD] model={self.display_name}",
            flush=True,
        )
        print(
            f"[LOAD] path={self.model_path}",
            flush=True,
        )
        print(
            f"[LOAD] python={sys.executable}",
            flush=True,
        )
        print(
            f"[LOAD] torch={torch.__version__}",
            flush=True,
        )
        print(
            f"[LOAD] transformers={transformers.__version__}",
            flush=True,
        )

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")

        torch.cuda.set_device(0)

        self.processor = None

        if self.model_kind == "gemma":
            from transformers import (
                AutoProcessor,
                Gemma3ForConditionalGeneration,
            )

            self.processor = AutoProcessor.from_pretrained(
                str(self.model_path),
                local_files_only=True,
            )
            self.tokenizer = self.processor.tokenizer
            model_class = Gemma3ForConditionalGeneration
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_path),
                local_files_only=True,
                use_fast=True,
            )
            model_class = AutoModelForCausalLM

        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"

        load_started = time.time()

        self.model = model_class.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )

        self.model.eval()

        free_bytes, total_bytes = torch.cuda.mem_get_info(0)

        print(
            f"[LOAD_OK] seconds={time.time() - load_started:.2f} "
            f"free_vram={free_bytes / 2**30:.2f}GiB "
            f"total_vram={total_bytes / 2**30:.2f}GiB",
            flush=True,
        )

    def generate(
        self,
        call_id: str,
        system_text: str,
        user_text: str,
        deterministic: bool,
        reference_length_text: str,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> dict[str, Any]:
        if self.model_kind == "gemma":
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": system_text + "\n\n" + user_text,
                        }
                    ],
                }
            ]

            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )

            if inputs["input_ids"].shape[1] > self.max_input_tokens:
                inputs = {
                    key: value[:, -self.max_input_tokens:]
                    if getattr(value, "ndim", 0) == 2
                    else value
                    for key, value in inputs.items()
                }

            prompt = ""
        else:
            prompt = render_chat(
                tokenizer=self.tokenizer,
                model_kind=self.model_kind,
                system_text=system_text,
                user_text=user_text,
            )

            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_input_tokens,
            )

        inputs = {
            key: value.to("cuda:0")
            for key, value in inputs.items()
        }

        prompt_tokens = int(
            inputs["input_ids"].shape[1]
        )

        max_new_tokens = adaptive_new_tokens(
            self.tokenizer,
            reference_length_text,
        )

        seed = stable_seed(call_id)

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(0)

        eos_token_ids = []

        if self.tokenizer.eos_token_id is not None:
            eos_token_ids.append(
                int(self.tokenizer.eos_token_id)
            )

        if self.model_kind == "gemma":
            end_of_turn_id = self.tokenizer.convert_tokens_to_ids(
                "<end_of_turn>"
            )

            if (
                isinstance(end_of_turn_id, int)
                and end_of_turn_id >= 0
                and end_of_turn_id not in eos_token_ids
            ):
                eos_token_ids.append(end_of_turn_id)

        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "use_cache": True,
            "pad_token_id": (
                self.tokenizer.pad_token_id
                if self.tokenizer.pad_token_id is not None
                else self.tokenizer.eos_token_id
            ),
            "eos_token_id": (
                eos_token_ids
                if len(eos_token_ids) > 1
                else eos_token_ids[0]
            ),
        }

        if deterministic:
            generate_kwargs.update({
                "do_sample": False,
            })
        else:
            generate_kwargs.update({
                "do_sample": True,
                "temperature": temperature,
                "top_p": top_p,
            })

        started = time.time()

        try:
            with torch.inference_mode():
                output_ids = self.model.generate(
                    **inputs,
                    **generate_kwargs,
                )
        except torch.OutOfMemoryError:
            print(
                f"[OOM_RETRY] call={call_id}",
                flush=True,
            )

            del inputs
            gc.collect()
            torch.cuda.empty_cache()

            reduced_limit = max(
                2048,
                self.max_input_tokens // 2,
            )

            reduced_prompt = self.tokenizer(
                prompt,
                return_tensors="pt",
                add_special_tokens=False,
                truncation=True,
                max_length=reduced_limit,
            )

            reduced_prompt = {
                key: value.to("cuda:0")
                for key, value in reduced_prompt.items()
            }

            prompt_tokens = int(
                reduced_prompt["input_ids"].shape[1]
            )

            generate_kwargs["max_new_tokens"] = max(
                64,
                max_new_tokens // 2,
            )

            torch.cuda.reset_peak_memory_stats(0)

            with torch.inference_mode():
                output_ids = self.model.generate(
                    **reduced_prompt,
                    **generate_kwargs,
                )

            inputs = reduced_prompt

        latency = time.time() - started

        generated_ids = output_ids[
            0,
            inputs["input_ids"].shape[1]:,
        ]

        raw_output = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()

        generated_tokens = int(
            generated_ids.shape[0]
        )

        peak_vram = int(
            torch.cuda.max_memory_allocated(0)
        )

        del output_ids
        del generated_ids
        del inputs

        return {
            "raw_output": raw_output,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "max_new_tokens": int(
                generate_kwargs["max_new_tokens"]
            ),
            "latency_seconds": latency,
            "seed": seed,
            "peak_vram_bytes": peak_vram,
        }


def make_call_id(
    model_key: str,
    experiment: str,
    example_id: str,
    index: int,
) -> str:
    return (
        f"{model_key}::{experiment}::"
        f"{example_id}::{index}"
    )


def build_base_record(
    model_key: str,
    experiment: str,
    example: dict[str, Any],
    call_index: int,
    call_id: str,
) -> dict[str, Any]:
    return {
        "call_id": call_id,
        "model_key": model_key,
        "model_name": MODEL_CONFIGS[model_key]["display_name"],
        "experiment": experiment,
        "call_index": call_index,
        "example_id": example.get("example_id"),
        "dataset": example.get("dataset"),
        "task": example.get("task"),
        "source_id": example.get("source_id"),
        "split": example.get("split"),
        "label_hallucination": label_value(example),
        "created_at": utc_now(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-key",
        required=True,
        choices=sorted(MODEL_CONFIGS),
    )

    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=4096,
    )

    parser.add_argument(
        "--status-every",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    model_key = args.model_key

    output_dir = (
        ROOT
        / "outputs"
        / "generations"
        / model_key
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    calls_path = output_dir / "calls.jsonl"
    failures_path = output_dir / "failures.jsonl"
    summary_path = output_dir / "summary.json"

    manifest_rows = read_jsonl(MANIFEST_PATH)
    jobs = read_jsonl(JOBS_PATH)

    examples = {
        str(row["example_id"]): row
        for row in manifest_rows
    }

    existing_rows = (
        read_jsonl(calls_path)
        if calls_path.exists()
        else []
    )

    completed: dict[str, dict[str, Any]] = {}

    for row in existing_rows:
        call_id = clean_text(row.get("call_id"))

        if call_id:
            completed[call_id] = row

    planned_calls = sum(
        int(row.get("planned_calls", 0))
        for row in jobs
    )

    print(
        f"[PLAN] model={model_key} "
        f"jobs={len(jobs)} "
        f"planned_calls={planned_calls} "
        f"already_complete={len(completed)}",
        flush=True,
    )

    generator = Generator(
        model_key=model_key,
        max_input_tokens=args.max_input_tokens,
    )

    new_successes = 0
    new_failures = 0
    worker_started = time.time()

    def save_revision_call(
        experiment: str,
        example: dict[str, Any],
        call_index: int,
        current_answer: str,
        system_text: str,
    ) -> str:
        nonlocal new_successes
        nonlocal new_failures

        example_id = str(example["example_id"])

        call_id = make_call_id(
            model_key,
            experiment,
            example_id,
            call_index,
        )

        if call_id in completed:
            return clean_text(
                completed[call_id].get(
                    "revised_response",
                    completed[call_id].get(
                        "raw_output",
                        current_answer,
                    ),
                )
            )

        user_text = format_task_block(
            tokenizer=generator.tokenizer,
            example=example,
            current_answer=current_answer,
            max_input_tokens=args.max_input_tokens,
        )

        try:
            generated = generator.generate(
                call_id=call_id,
                system_text=system_text,
                user_text=user_text,
                deterministic=True,
                reference_length_text=current_answer,
            )

            critique, revised, parse_ok = (
                parse_revision_output(
                    generated["raw_output"]
                )
            )

            record = build_base_record(
                model_key=model_key,
                experiment=experiment,
                example=example,
                call_index=call_index,
                call_id=call_id,
            )

            record.update({
                "prompt_variant": (
                    "main"
                    if experiment in {
                        "main",
                        "third_round",
                    }
                    else "alternative"
                ),
                "source_response": current_answer,
                "critique": critique,
                "revised_response": revised,
                "json_parse_ok": parse_ok,
                **generated,
            })

            append_jsonl(calls_path, record)
            completed[call_id] = record
            new_successes += 1

            return revised

        except Exception as exc:
            failure = build_base_record(
                model_key=model_key,
                experiment=experiment,
                example=example,
                call_index=call_index,
                call_id=call_id,
            )

            failure.update({
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })

            append_jsonl(failures_path, failure)
            new_failures += 1

            print(
                f"[FAIL] {call_id}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

            gc.collect()
            torch.cuda.empty_cache()

            return current_answer

    def save_direct_sample(
        example: dict[str, Any],
        sample_index: int,
    ) -> None:
        nonlocal new_successes
        nonlocal new_failures

        experiment = "stochastic"
        example_id = str(example["example_id"])

        call_id = make_call_id(
            model_key,
            experiment,
            example_id,
            sample_index,
        )

        if call_id in completed:
            return

        user_text = format_task_block(
            tokenizer=generator.tokenizer,
            example=example,
            current_answer=None,
            max_input_tokens=args.max_input_tokens,
        )

        try:
            generated = generator.generate(
                call_id=call_id,
                system_text=DIRECT_SYSTEM,
                user_text=user_text,
                deterministic=False,
                temperature=0.7,
                top_p=0.9,
                reference_length_text=clean_text(
                    example.get("response_text")
                ),
            )

            record = build_base_record(
                model_key=model_key,
                experiment=experiment,
                example=example,
                call_index=sample_index,
                call_id=call_id,
            )

            record.update({
                "prompt_variant": "stochastic_direct",
                "sample_text": generated["raw_output"],
                "temperature": 0.7,
                "top_p": 0.9,
                **generated,
            })

            append_jsonl(calls_path, record)
            completed[call_id] = record
            new_successes += 1

        except Exception as exc:
            failure = build_base_record(
                model_key=model_key,
                experiment=experiment,
                example=example,
                call_index=sample_index,
                call_id=call_id,
            )

            failure.update({
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })

            append_jsonl(failures_path, failure)
            new_failures += 1

            print(
                f"[FAIL] {call_id}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

            gc.collect()
            torch.cuda.empty_cache()

    def save_no_critique(
        example: dict[str, Any],
    ) -> None:
        nonlocal new_successes
        nonlocal new_failures

        experiment = "no_critique"
        example_id = str(example["example_id"])

        call_id = make_call_id(
            model_key,
            experiment,
            example_id,
            1,
        )

        if call_id in completed:
            return

        original_response = clean_text(
            example.get("response_text")
        )

        user_text = format_task_block(
            tokenizer=generator.tokenizer,
            example=example,
            current_answer=original_response,
            max_input_tokens=args.max_input_tokens,
        )

        try:
            generated = generator.generate(
                call_id=call_id,
                system_text=NO_CRITIQUE_SYSTEM,
                user_text=user_text,
                deterministic=True,
                reference_length_text=original_response,
            )

            record = build_base_record(
                model_key=model_key,
                experiment=experiment,
                example=example,
                call_index=1,
                call_id=call_id,
            )

            record.update({
                "prompt_variant": "no_critique",
                "source_response": original_response,
                "revised_response": generated["raw_output"],
                "critique": "",
                "json_parse_ok": None,
                **generated,
            })

            append_jsonl(calls_path, record)
            completed[call_id] = record
            new_successes += 1

        except Exception as exc:
            failure = build_base_record(
                model_key=model_key,
                experiment=experiment,
                example=example,
                call_index=1,
                call_id=call_id,
            )

            failure.update({
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })

            append_jsonl(failures_path, failure)
            new_failures += 1

            print(
                f"[FAIL] {call_id}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

            gc.collect()
            torch.cuda.empty_cache()

    processed_jobs = 0

    try:
        for job in jobs:
            processed_jobs += 1

            experiment = str(job["experiment"])
            example_id = str(job["example_id"])

            example = examples.get(example_id)

            if example is None:
                append_jsonl(
                    failures_path,
                    {
                        "created_at": utc_now(),
                        "model_key": model_key,
                        "experiment": experiment,
                        "example_id": example_id,
                        "error_type": "MissingExample",
                        "error": (
                            "Example ID not present in manifest"
                        ),
                    },
                )
                new_failures += 1
                continue

            if experiment == "main":
                current = clean_text(
                    example.get("response_text")
                )

                current = save_revision_call(
                    experiment="main",
                    example=example,
                    call_index=1,
                    current_answer=current,
                    system_text=MAIN_SYSTEM,
                )

                save_revision_call(
                    experiment="main",
                    example=example,
                    call_index=2,
                    current_answer=current,
                    system_text=MAIN_SYSTEM,
                )

            elif experiment == "stochastic":
                for sample_index in (1, 2, 3):
                    save_direct_sample(
                        example,
                        sample_index,
                    )

            elif experiment == "third_round":
                main_round_2_id = make_call_id(
                    model_key,
                    "main",
                    example_id,
                    2,
                )

                main_round_2 = completed.get(
                    main_round_2_id
                )

                if main_round_2 is None:
                    append_jsonl(
                        failures_path,
                        {
                            "created_at": utc_now(),
                            "model_key": model_key,
                            "experiment": experiment,
                            "example_id": example_id,
                            "error_type": "MissingDependency",
                            "error": (
                                "Main round 2 is unavailable"
                            ),
                        },
                    )
                    new_failures += 1
                else:
                    current = clean_text(
                        main_round_2.get(
                            "revised_response",
                            main_round_2.get("raw_output"),
                        )
                    )

                    save_revision_call(
                        experiment="third_round",
                        example=example,
                        call_index=3,
                        current_answer=current,
                        system_text=MAIN_SYSTEM,
                    )

            elif experiment == "no_critique":
                save_no_critique(example)

            elif experiment == "alternative_prompt":
                current = clean_text(
                    example.get("response_text")
                )

                current = save_revision_call(
                    experiment="alternative_prompt",
                    example=example,
                    call_index=1,
                    current_answer=current,
                    system_text=ALTERNATIVE_SYSTEM,
                )

                save_revision_call(
                    experiment="alternative_prompt",
                    example=example,
                    call_index=2,
                    current_answer=current,
                    system_text=ALTERNATIVE_SYSTEM,
                )

            else:
                append_jsonl(
                    failures_path,
                    {
                        "created_at": utc_now(),
                        "model_key": model_key,
                        "experiment": experiment,
                        "example_id": example_id,
                        "error_type": "UnknownExperiment",
                        "error": experiment,
                    },
                )
                new_failures += 1

            if (
                processed_jobs % args.status_every == 0
                or processed_jobs == len(jobs)
            ):
                elapsed = max(
                    0.001,
                    time.time() - worker_started,
                )

                print(
                    f"[STATUS] model={model_key} "
                    f"jobs={processed_jobs}/{len(jobs)} "
                    f"unique_calls={len(completed)}/"
                    f"{planned_calls} "
                    f"new_ok={new_successes} "
                    f"new_failed={new_failures} "
                    f"calls_per_min="
                    f"{new_successes / elapsed * 60:.2f}",
                    flush=True,
                )

    except KeyboardInterrupt:
        print(
            f"[INTERRUPTED] model={model_key}; "
            f"progress is already saved",
            flush=True,
        )

    all_existing = read_jsonl(calls_path)

    unique_calls = {
        clean_text(row.get("call_id")): row
        for row in all_existing
        if clean_text(row.get("call_id"))
    }

    by_experiment: dict[str, int] = {}

    for row in unique_calls.values():
        experiment = clean_text(
            row.get("experiment")
        )

        by_experiment[experiment] = (
            by_experiment.get(experiment, 0) + 1
        )

    summary = {
        "model_key": model_key,
        "model_name": MODEL_CONFIGS[
            model_key
        ]["display_name"],
        "updated_at": utc_now(),
        "planned_calls": planned_calls,
        "completed_unique_calls": len(unique_calls),
        "remaining_calls": max(
            0,
            planned_calls - len(unique_calls),
        ),
        "complete": len(unique_calls) >= planned_calls,
        "new_successes_this_run": new_successes,
        "new_failures_this_run": new_failures,
        "calls_by_experiment": by_experiment,
        "calls_path": str(calls_path),
        "failures_path": str(failures_path),
    }

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print("=" * 76, flush=True)
    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )

    del generator
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
