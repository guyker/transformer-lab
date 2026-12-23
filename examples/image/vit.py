"""Classify an image with Vision Transformer (ViT), trained on ImageNet.

Run: uv run python -m examples.image.vit photo.jpg --top-k 3
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import AutoImageProcessor, pipeline

from core.cli import run_single_cli
from core.device import pick_device
from core.image import load_rgb
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "google/vit-base-patch16-224"

DEFAULT_TOP_K = 5
MAX_TOP_K = 20


@lru_cache(maxsize=1)
def get_classifier():
    # The checkpoint's processor resizes and normalizes pixels; PIL needs no torchvision.
    processor = AutoImageProcessor.from_pretrained(MODEL_ID, use_fast=False)
    return pipeline(
        "image-classification", model=MODEL_ID, image_processor=processor, device=pick_device()
    )


def analyze(
    image_path: str,
    top_k: int = DEFAULT_TOP_K,
) -> ClassificationResult:
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Choose between 1 and {MAX_TOP_K} image labels.")
    started = time.perf_counter()
    image = load_rgb(image_path)
    classifier = get_classifier()
    # ViT treats image patches as tokens. The pipeline returns top ImageNet labels and scores.
    scores = classifier(image, top_k=top_k)
    return ClassificationResult(
        "image category",
        MODEL_ID,
        str(classifier.device),
        time.perf_counter() - started,
        [Prediction(item["label"], item["score"]) for item in scores],
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Classify an image with ViT.", "image", top_k=DEFAULT_TOP_K)
