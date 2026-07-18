from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def gpu_status(prefix: str) -> None:
    if not torch.cuda.is_available():
        print(f"{prefix} CUDA unavailable", flush=True)
        return

    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    print(
        f"{prefix} GPU={torch.cuda.get_device_name(0)} "
        f"free={free_bytes / 2**30:.2f} GiB "
        f"total={total_bytes / 2**30:.2f} GiB",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kind",
        required=True,
        choices=["qwen", "mistral", "gemma"],
    )
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    model_path = Path(args.model)

    print("=" * 72, flush=True)
    print(f"kind={args.kind}", flush=True)
    print(f"model={model_path}", flush=True)
    print(f"python={sys.executable}", flush=True)
    print(f"torch={torch.__version__}", flush=True)
    print(f"transformers={transformers.__version__}", flush=True)
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)

    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    torch.cuda.set_device(0)
    gpu_status("[BEFORE]")

    started = time.time()

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        use_fast=True,
    )

    if args.kind == "gemma":
        from transformers import Gemma3ForCausalLM
        model_class = Gemma3ForCausalLM
    else:
        model_class = AutoModelForCausalLM

    model = model_class.from_pretrained(
        str(model_path),
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model.eval()

    gpu_status("[LOADED]")
    print(f"[LOAD_TIME] {time.time() - started:.2f} s", flush=True)

    messages = [
        {
            "role": "user",
            "content": (
                "Reply in one short sentence: "
                "What is the capital of France?"
            ),
        }
    ]

    template_kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }

    if args.kind == "qwen":
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                enable_thinking=False,
                **template_kwargs,
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                messages,
                **template_kwargs,
            )
    else:
        prompt = tokenizer.apply_chat_template(
            messages,
            **template_kwargs,
        )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    )
    inputs = {
        key: value.to("cuda:0")
        for key, value in inputs.items()
    }

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = eos_id

    generation_started = time.time()

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
            use_cache=True,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )

    generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

    print(f"[OUTPUT] {answer}", flush=True)
    print(
        f"[GEN_TIME] {time.time() - generation_started:.2f} s",
        flush=True,
    )
    print("[SMOKE_OK]", flush=True)

    del output_ids
    del inputs
    del model
    del tokenizer

    gc.collect()
    torch.cuda.empty_cache()
    gpu_status("[AFTER]")


if __name__ == "__main__":
    main()
