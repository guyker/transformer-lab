"""Classify English text into seven emotion labels with DistilRoBERTa.

Run: uv run python -m examples.text.emotion "I can't wait to see you!" --top-k 3
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import pipeline

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "j-hartmann/emotion-english-distilroberta-base"

DEFAULT_TOP_K = 3
MAX_TOP_K = 7
DEFAULT_MAX_TOKENS = 128
MAX_TOKENS = 512


@lru_cache(maxsize=1)
def get_classifier():
    # A pipeline bundles the tokenizer, the model and the post-processing (softmax + labels).
    # lru_cache keeps one loaded copy, so only the first run pays the download and load time.
    return pipeline("text-classification", model=MODEL_ID, device=pick_device())


def analyze(
    text: str,
    top_k: int = DEFAULT_TOP_K,
    *,
    max_length: int = DEFAULT_MAX_TOKENS,
) -> ClassificationResult:
    if not text.strip():
        raise ValueError("Enter text to classify.")
    if not 1 <= top_k <= MAX_TOP_K or not 8 <= max_length <= MAX_TOKENS:
        raise ValueError("Use 1-7 labels and a token limit from 8 to 512.")
    started = time.perf_counter()
    classifier = get_classifier()
    # The tokenizer trims long text to max_length tokens; the head scores all seven emotions
    # (anger, disgust, fear, joy, neutral, sadness, surprise) with one softmax, so they sum to 1.
    # top_k only chooses how many of them to return, best first.
    scores = classifier(text, truncation=True, max_length=max_length, top_k=top_k)
    return ClassificationResult(
        "emotion",
        MODEL_ID,
        str(classifier.device),
        time.perf_counter() - started,
        [Prediction(item["label"], item["score"]) for item in scores],
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Classify English text by emotion.",
        "text",
        top_k=DEFAULT_TOP_K,
        max_length=DEFAULT_MAX_TOKENS,
    )
