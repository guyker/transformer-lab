"""Classify the tone of financial news as positive, negative or neutral with FinBERT.

Run: uv run python -m examples.text.financial_sentiment "Quarterly revenue beat expectations."
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import pipeline

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "ProsusAI/finbert"

DEFAULT_TOP_K = 3


@lru_cache(maxsize=1)
def get_classifier():
    # FinBERT is BERT further pre-trained on financial text and then fine-tuned on the
    # Financial PhraseBank, so words like "cut", "beat" or "guidance" carry market meaning.
    return pipeline("text-classification", model=MODEL_ID, device=pick_device())


def analyze(text: str, top_k: int = DEFAULT_TOP_K) -> ClassificationResult:
    if not text.strip():
        raise ValueError("Enter a financial sentence to classify.")
    if not 1 <= top_k <= 3:
        raise ValueError("Choose between 1 and 3 labels.")
    started = time.perf_counter()
    classifier = get_classifier()
    # Unlike movie-review sentiment, there is an explicit "neutral" class: most financial
    # statements are factual. One softmax over the three classes gives the probabilities.
    scores = classifier(text, truncation=True, max_length=512, top_k=top_k)
    return ClassificationResult(
        "market sentiment",
        MODEL_ID,
        str(classifier.device),
        time.perf_counter() - started,
        [Prediction(item["label"], item["score"]) for item in scores],
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Classify financial sentiment.", "text", top_k=DEFAULT_TOP_K)
