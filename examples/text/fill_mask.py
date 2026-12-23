"""Guess a hidden word with BERT: the masked language modelling task it was pre-trained on.

Run: uv run python -m examples.text.fill_mask "Paris is the [MASK] of France." --top-k 5
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import pipeline

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "google-bert/bert-base-uncased"

DEFAULT_TOP_K = 5
MAX_TOP_K = 20


@lru_cache(maxsize=1)
def get_filler():
    return pipeline("fill-mask", model=MODEL_ID, device=pick_device())


def analyze(text: str, top_k: int = DEFAULT_TOP_K) -> ClassificationResult:
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Choose between 1 and {MAX_TOP_K} candidates.")
    filler = get_filler()
    # BERT marks the hidden position with its special token "[MASK]". "___" is accepted as a
    # friendlier spelling and replaced here.
    text = text.replace("___", filler.tokenizer.mask_token)
    if text.count(filler.tokenizer.mask_token) != 1:
        raise ValueError("Write exactly one [MASK] (or ___) where a word is missing.")
    started = time.perf_counter()
    # During pre-training BERT saw millions of sentences with 15% of tokens hidden and learned to
    # predict them from BOTH sides of the context. The output at the [MASK] position is a score
    # for every one of its ~30,000 vocabulary tokens; softmax turns them into probabilities.
    candidates = filler(text, top_k=top_k)
    return ClassificationResult(
        "missing word",
        MODEL_ID,
        str(filler.device),
        time.perf_counter() - started,
        [Prediction(item["token_str"], item["score"]) for item in candidates],
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Fill in a [MASK] with BERT.", "text", top_k=DEFAULT_TOP_K)
