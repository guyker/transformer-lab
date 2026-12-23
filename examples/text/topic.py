"""Rank candidate topics for English text without training a new classifier.

Run: uv run python -m examples.text.topic "The team won the final." --top-k 2
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import pipeline

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "typeform/distilbert-base-uncased-mnli"

TOPICS = ("business", "politics", "science", "sports", "technology")
DEFAULT_TOP_K = 3


@lru_cache(maxsize=1)
def get_classifier():
    return pipeline("zero-shot-classification", model=MODEL_ID, device=pick_device())


def analyze(
    text: str,
    top_k: int = DEFAULT_TOP_K,
) -> ClassificationResult:
    if not text.strip():
        raise ValueError("Enter text to classify.")
    if not 1 <= top_k <= len(TOPICS):
        raise ValueError(f"Choose between 1 and {len(TOPICS)} topics.")
    started = time.perf_counter()
    classifier = get_classifier()
    # DistilBERT scores whether the input supports "This text is about {topic}."
    # Change TOPICS to try a different vocabulary; the scores compete across the given labels.
    output = classifier(
        text,
        candidate_labels=list(TOPICS),
        hypothesis_template="This text is about {}.",
        multi_label=False,
    )
    predictions = [
        Prediction(label, score)
        for label, score in zip(output["labels"], output["scores"], strict=True)
    ]
    return ClassificationResult(
        "topic",
        MODEL_ID,
        str(classifier.device),
        time.perf_counter() - started,
        predictions[:top_k],
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Rank five candidate topics.", "text", top_k=DEFAULT_TOP_K)
