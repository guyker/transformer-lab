"""Identify the programming language of a code snippet with CodeBERTa.

Run: uv run python -m examples.code.language_id "def add(a, b):\n    return a + b"
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import pipeline

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "huggingface/CodeBERTa-language-id"

LANGUAGE_COUNT = 6  # go, java, javascript, php, python, ruby
DEFAULT_TOP_K = 3


@lru_cache(maxsize=1)
def get_classifier():
    # CodeBERTa is a small RoBERTa pre-trained on GitHub code (CodeSearchNet), with a
    # byte-level BPE tokenizer learned on code, so "def", "func" or "$this" are cheap tokens.
    return pipeline("text-classification", model=MODEL_ID, device=pick_device())


def analyze(code: str, top_k: int = DEFAULT_TOP_K) -> ClassificationResult:
    if not code.strip():
        raise ValueError("Paste a code snippet to identify.")
    if not 1 <= top_k <= LANGUAGE_COUNT:
        raise ValueError(f"Choose between 1 and {LANGUAGE_COUNT} languages.")
    started = time.perf_counter()
    classifier = get_classifier()
    # Whitespace and punctuation are kept by the tokenizer, so indentation, braces and
    # semicolons are all evidence. Only six languages exist: C# code is still forced into one.
    scores = classifier(code, truncation=True, max_length=512, top_k=top_k)
    return ClassificationResult(
        "language",
        MODEL_ID,
        str(classifier.device),
        time.perf_counter() - started,
        [Prediction(item["label"], item["score"]) for item in scores],
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Identify a code snippet's language.", "code", top_k=DEFAULT_TOP_K)
