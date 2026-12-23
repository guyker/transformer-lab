"""Compare two sizes of the same instruction-tuned model (SmolLM2 135M vs 360M) on one prompt.

Run: uv run python -m examples.generation.model_size "What causes the seasons on Earth?"
"""

from __future__ import annotations

import gc
import time
from functools import lru_cache

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.cli import run_single_cli
from core.device import pick_device
from core.result import TableResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
LARGER_MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
MODEL_IDS = (MODEL_ID, LARGER_MODEL_ID)

DEFAULT_MAX_NEW_TOKENS = 80
MAX_NEW_TOKENS = 512
HEADERS = ["model", "parameters", "seconds", "tokens/s", "reply"]


# maxsize=1: loading the second model evicts the first, so only one sits in memory at a time.
@lru_cache(maxsize=1)
def load_model(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).to(pick_device()).eval()
    return tokenizer, model


def free_memory() -> None:
    load_model.cache_clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_one(model_id: str, prompt: str, max_new_tokens: int) -> list[object]:
    tokenizer, model = load_model(model_id)
    device = pick_device()
    # Both sizes share the same tokenizer and ChatML chat template, so they see identical tokens.
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
    # Greedy decoding (do_sample=False) removes randomness, so differences come from the model.
    settings = {"do_sample": False, "pad_token_id": tokenizer.eos_token_id}
    with torch.no_grad():
        # A one-token warm-up keeps one-off costs (CUDA kernels, caches) out of the timing.
        model.generate(**inputs, max_new_tokens=1, **settings)
        if device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, **settings)
        if device == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - started
    new_ids = output_ids[0, inputs["input_ids"].shape[1] :]
    reply = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    # Parameters are the learned weights; more of them usually means better answers but
    # more memory and more arithmetic for every generated token.
    parameters = sum(p.numel() for p in model.parameters())
    return [
        model_id.split("/")[-1],
        f"{parameters / 1e6:.0f} M",
        round(seconds, 2),
        round(len(new_ids) / seconds, 1),
        reply,
    ]


def analyze(prompt: str, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS) -> TableResult:
    if not prompt.strip():
        raise ValueError("Enter a prompt for both models.")
    if not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
        raise ValueError(f"Max new tokens must be between 1 and {MAX_NEW_TOKENS}.")
    started = time.perf_counter()
    rows = []
    # Load and run the models one after the other, releasing GPU memory in between.
    for model_id in MODEL_IDS:
        rows.append(run_one(model_id, prompt.strip(), max_new_tokens))
        free_memory()
    small, large = rows
    note = f"The larger model generated {small[3] / large[3]:.1f}x slower per token."
    if large[3] > small[3]:
        note = "The larger model was not slower here: small models leave the GPU underused."
    return TableResult(
        ", ".join(MODEL_IDS), pick_device(), time.perf_counter() - started, HEADERS, rows, note
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Compare SmolLM2 135M and 360M on one prompt.",
        "prompt",
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    )
