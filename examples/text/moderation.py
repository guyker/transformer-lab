"""Score a comment for moderation categories with a BERT model trained on the Jigsaw challenge.

Run: uv run python -m examples.text.moderation "Thanks, that was really helpful!" --top-k 6
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import pipeline

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "unitary/toxic-bert"

LABEL_COUNT = 6  # toxic, severe_toxic, obscene, threat, insult, identity_hate
DEFAULT_TOP_K = 6
DEFAULT_MAX_TOKENS = 256
MAX_TOKENS = 512


@lru_cache(maxsize=1)
def get_classifier():
    # A pipeline bundles the tokenizer, BERT and the label names from the model config.
    return pipeline("text-classification", model=MODEL_ID, device=pick_device())


def analyze(
    text: str,
    top_k: int = DEFAULT_TOP_K,
    *,
    max_length: int = DEFAULT_MAX_TOKENS,
) -> ClassificationResult:
    if not text.strip():
        raise ValueError("Enter a comment to score.")
    if not 1 <= top_k <= LABEL_COUNT or not 8 <= max_length <= MAX_TOKENS:
        raise ValueError(f"Use 1-{LABEL_COUNT} labels and a token limit from 8 to {MAX_TOKENS}.")
    started = time.perf_counter()
    classifier = get_classifier()
    # This is a MULTI-LABEL model: a comment can be both an insult and obscene, or neither.
    # So each label's logit goes through its own sigmoid (an independent yes/no probability)
    # instead of one softmax, which would force the six scores to compete and sum to 1.
    # A polite comment therefore scores low on every label rather than "100% something".
    scores = classifier(
        text,
        truncation=True,
        max_length=max_length,
        top_k=None,  # return every label, sorted best first
        function_to_apply="sigmoid",
    )
    return ClassificationResult(
        "moderation",
        MODEL_ID,
        str(classifier.device),
        time.perf_counter() - started,
        # Scores are independent, so they do not sum to 1; read each one as its own probability.
        [Prediction(item["label"], item["score"]) for item in scores[:top_k]],
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Score a comment for moderation categories.",
        "text",
        top_k=DEFAULT_TOP_K,
        max_length=DEFAULT_MAX_TOKENS,
    )
