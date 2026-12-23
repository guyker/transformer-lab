"""Predict a 1-5 star product review rating in six languages with multilingual BERT.

Run: uv run python -m examples.text.review_stars "Das Produkt ist ganz okay, aber teuer."
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import pipeline

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "nlptown/bert-base-multilingual-uncased-sentiment"

STARS = 5
DEFAULT_TOP_K = 5


@lru_cache(maxsize=1)
def get_classifier():
    # Multilingual BERT shares one vocabulary across 100+ languages; this head was fine-tuned on
    # product reviews in English, Dutch, German, French, Spanish and Italian.
    return pipeline("text-classification", model=MODEL_ID, device=pick_device())


def analyze(text: str, top_k: int = DEFAULT_TOP_K) -> ClassificationResult:
    if not text.strip():
        raise ValueError("Enter a review to rate.")
    if not 1 <= top_k <= STARS:
        raise ValueError(f"Choose between 1 and {STARS} ratings.")
    started = time.perf_counter()
    classifier = get_classifier()
    # Ask for all five labels ("1 star" ... "5 stars") so the expected rating can use them all.
    scores = classifier(text, truncation=True, max_length=512, top_k=None)
    # The labels are ordered classes, so a probability-weighted average is meaningful:
    # 50% "4 stars" + 50% "5 stars" is an expected rating of 4.5.
    expected = sum(int(item["label"][0]) * item["score"] for item in scores)
    return ClassificationResult(
        f"rating (expected {expected:.1f} stars)",
        MODEL_ID,
        str(classifier.device),
        time.perf_counter() - started,
        [Prediction(item["label"], item["score"]) for item in scores[:top_k]],
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Rate a product review from 1 to 5 stars.", "text", top_k=DEFAULT_TOP_K)
