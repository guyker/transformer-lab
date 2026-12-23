"""Judge whether an English sentence is grammatically acceptable (the CoLA task).

Run: uv run python -m examples.text.grammar "The cat sat on the mat."
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "textattack/distilbert-base-uncased-CoLA"

# The checkpoint's config only says LABEL_0 / LABEL_1. CoLA uses 0 = unacceptable and
# 1 = acceptable, so we attach readable names ourselves.
LABELS = ("unacceptable", "acceptable")


@lru_cache(maxsize=1)
def get_model():
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to(device).eval()
    return tokenizer, model, device


def analyze(text: str) -> ClassificationResult:
    if not text.strip():
        raise ValueError("Enter a sentence to check.")
    started = time.perf_counter()
    tokenizer, model, device = get_model()
    # The tokenizer lower-cases the text (an "uncased" model) and splits it into word pieces.
    inputs = tokenizer(text, truncation=True, max_length=128, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    # Two logits -> softmax -> two probabilities that sum to 1.
    probabilities = torch.softmax(logits, dim=-1).tolist()
    predictions = sorted(
        (Prediction(label, score) for label, score in zip(LABELS, probabilities, strict=True)),
        key=lambda prediction: prediction.score,
        reverse=True,
    )
    return ClassificationResult(
        "grammar", MODEL_ID, device, time.perf_counter() - started, predictions
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Check whether a sentence is grammatical.", "text")
