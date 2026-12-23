"""English sentiment with DistilBERT, fine-tuned on SST-2 movie reviews.

The pipeline tokenizes the input, classifies it as positive or negative, and
returns the label probabilities. It is not a general-purpose judge of tone.

Run: uv run python -m examples.text.sentiment "I enjoyed this film." --max-length 64
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from functools import lru_cache

from transformers import pipeline

from core.device import pick_device
from core.result import ClassificationResult
from core.result import top_k as select_top_k

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

DEFAULT_MAX_TOKENS = 128
MAX_TOKENS = 512
DEFAULT_TOP_K = 2


@lru_cache(maxsize=1)
def get_classifier():
    # Reuse the tokenizer and model between runs; the first run may download them.
    return pipeline("text-classification", model=MODEL_ID, device=pick_device())


def analyze(
    text: str,
    top_k: int = DEFAULT_TOP_K,
    *,
    max_length: int = DEFAULT_MAX_TOKENS,
    progress: Callable[[int, int], None] | None = None,
) -> ClassificationResult:
    if not text.strip():
        raise ValueError("Enter text to classify.")
    if not 1 <= top_k <= DEFAULT_TOP_K or not 8 <= max_length <= MAX_TOKENS:
        raise ValueError("Use 1–2 labels and a token limit from 8 to 512.")

    started = time.perf_counter()
    classifier = get_classifier()
    # The tokenizer trims long text before DistilBERT scores both SST-2 labels.
    scores = classifier(text, truncation=True, max_length=max_length, top_k=None)
    if progress is not None:
        progress(1, 1)

    # Rank the two scores, then display only the number of labels the user asked for.
    return ClassificationResult(
        characteristic="sentiment",
        model_id=MODEL_ID,
        device=str(classifier.device),
        elapsed_seconds=time.perf_counter() - started,
        overall=select_top_k({item["label"]: item["score"] for item in scores}, top_k),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify English sentiment with DistilBERT.")
    parser.add_argument("text")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_TOKENS)
    args = parser.parse_args()
    try:
        result = analyze(args.text, args.top_k, max_length=args.max_length)
    except ValueError as error:
        parser.error(str(error))
    for prediction in result.overall:
        print(f"{prediction.label}: {prediction.score:.1%}")
