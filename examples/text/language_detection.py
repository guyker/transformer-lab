"""Detect which of 20 languages a text is written in, with a fine-tuned XLM-RoBERTa.

Run: uv run python -m examples.text.language_detection "Bonjour tout le monde" --top-k 3
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import pipeline

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "papluca/xlm-roberta-base-language-detection"

# The model predicts ISO 639-1 codes; these names make the result readable.
LANGUAGES = {
    "ar": "Arabic", "bg": "Bulgarian", "de": "German", "el": "Greek", "en": "English",
    "es": "Spanish", "fr": "French", "hi": "Hindi", "it": "Italian", "ja": "Japanese",
    "nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "ru": "Russian", "sw": "Swahili",
    "th": "Thai", "tr": "Turkish", "ur": "Urdu", "vi": "Vietnamese", "zh": "Chinese",
}  # fmt: skip
DEFAULT_TOP_K = 3
MAX_TOP_K = len(LANGUAGES)


@lru_cache(maxsize=1)
def get_classifier():
    # XLM-RoBERTa was pre-trained on text in 100 languages and shares one SentencePiece
    # vocabulary across them, so a single classification head can tell languages apart.
    return pipeline("text-classification", model=MODEL_ID, device=pick_device())


def analyze(text: str, top_k: int = DEFAULT_TOP_K) -> ClassificationResult:
    if not text.strip():
        raise ValueError("Enter text to identify.")
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Choose between 1 and {MAX_TOP_K} languages.")
    started = time.perf_counter()
    classifier = get_classifier()
    # One softmax over the 20 language codes: the scores compete and sum to 1.
    # Hebrew is NOT one of the 20, so Hebrew text is forced onto the closest-looking option;
    # a low top score is the hint that the language is outside the training set.
    scores = classifier(text, truncation=True, max_length=512, top_k=top_k)
    return ClassificationResult(
        "language",
        MODEL_ID,
        str(classifier.device),
        time.perf_counter() - started,
        [
            Prediction(
                f"{LANGUAGES.get(item['label'], item['label'])} ({item['label']})", item["score"]
            )
            for item in scores
        ],
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Detect the language of a text.", "text", top_k=DEFAULT_TOP_K)
