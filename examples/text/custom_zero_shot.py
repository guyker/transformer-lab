"""Classify text against your own labels, in many languages, with a multilingual NLI model.

Run: uv run python -m examples.text.custom_zero_shot "Ich liebe dieses Restaurant" \
    --labels "food, travel, sport"
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import pipeline

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

DEFAULT_LABELS = "food, travel, sport, technology, politics"
DEFAULT_TEMPLATE = "This text is about {}."
MAX_LABELS = 20


@lru_cache(maxsize=1)
def get_classifier():
    return pipeline("zero-shot-classification", model=MODEL_ID, device=pick_device())


def analyze(
    text: str,
    labels: str = DEFAULT_LABELS,
    hypothesis_template: str = DEFAULT_TEMPLATE,
    multi_label: bool = False,
) -> ClassificationResult:
    candidates = [label.strip() for label in labels.split(",") if label.strip()]
    if not text.strip():
        raise ValueError("Enter text to classify.")
    if not 1 <= len(candidates) <= MAX_LABELS:
        raise ValueError(f"Give between 1 and {MAX_LABELS} comma-separated labels.")
    if "{}" not in hypothesis_template:
        raise ValueError("The hypothesis template needs {} where the label goes.")
    started = time.perf_counter()
    classifier = get_classifier()
    # Each label is placed in the template ("This text is about food.") and paired with the text.
    # The model, trained on natural language inference in 15 languages, scores whether the text
    # ENTAILS that hypothesis. The text and labels may even be in different languages.
    # multi_label=False: softmax across labels (they compete; pick one topic).
    # multi_label=True: each label is scored independently (entailment vs contradiction).
    output = classifier(
        text,
        candidate_labels=candidates,
        hypothesis_template=hypothesis_template,
        multi_label=multi_label,
    )
    return ClassificationResult(
        "label",
        MODEL_ID,
        str(classifier.device),
        time.perf_counter() - started,
        [
            Prediction(label, score)
            for label, score in zip(output["labels"], output["scores"], strict=True)
        ],
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Zero-shot classification with your own labels.",
        "text",
        labels=DEFAULT_LABELS,
        hypothesis_template=DEFAULT_TEMPLATE,
        multi_label=False,
    )
