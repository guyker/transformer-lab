"""Show GPT-2's probability for every candidate next token after a prompt.

Run: uv run python -m examples.internals.next_token "The capital of France is" --top-k 10
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "openai-community/gpt2"

DEFAULT_TOP_K = 10
MAX_TOP_K = 50
# GPT-2 has 1,024 position embeddings; we keep the most recent tokens of a longer prompt.
MAX_PROMPT_TOKENS = 1024


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(device).eval()
    return tokenizer, model, device


def readable(token: str) -> str:
    """Make whitespace inside a token visible: a leading space is part of the token."""
    return token.replace(" ", "␣").replace("\n", "↵").replace("\t", "⇥") or "(empty)"


def analyze(prompt: str, top_k: int = DEFAULT_TOP_K) -> ClassificationResult:
    if not prompt.strip():
        raise ValueError("Enter a prompt to continue.")
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Choose between 1 and {MAX_TOP_K} tokens.")
    started = time.perf_counter()
    tokenizer, model, device = load_model()

    # Byte-pair encoding splits the prompt into sub-word tokens. A trailing space matters: GPT-2
    # stores most words WITH their leading space (" Paris"), so "is " and "is" predict differently.
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids[:, -MAX_PROMPT_TOKENS:]
    with torch.inference_mode():
        logits = model(input_ids.to(device)).logits
    # The model outputs one logit (an unnormalised score) per vocabulary entry for EVERY
    # position; only the last position predicts what comes after the prompt.
    last = logits[0, -1]
    # Softmax turns the 50,257 logits into probabilities that add up to 1: exp(logit) divided by
    # the sum of all exps. Generation would then pick (or sample) one token and repeat.
    probabilities = last.softmax(-1)
    best = torch.topk(probabilities, top_k)
    predictions = [
        Prediction(f"{readable(tokenizer.decode([index]))}  (id {index})", score)
        for score, index in zip(best.values.tolist(), best.indices.tolist(), strict=True)
    ]
    return ClassificationResult(
        "next token", MODEL_ID, device, time.perf_counter() - started, predictions
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Show GPT-2's next-token probabilities.", "prompt", top_k=DEFAULT_TOP_K)
