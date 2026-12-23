"""Classify an image step by step with ResNet-50, a convolutional baseline for ViT.

Run: uv run python -m examples.image.resnet photo.jpg --top-k 3
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

from core.cli import run_single_cli
from core.device import pick_device
from core.image import load_rgb
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "microsoft/resnet-50"

DEFAULT_TOP_K = 5
MAX_TOP_K = 20


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    processor = AutoImageProcessor.from_pretrained(MODEL_ID, use_fast=False)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def analyze(
    image_path: str,
    top_k: int = DEFAULT_TOP_K,
) -> ClassificationResult:
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Choose between 1 and {MAX_TOP_K} image labels.")
    started = time.perf_counter()
    image = load_rgb(image_path)
    processor, model, device = load_model()
    # Preprocess one RGB image into a (batch, channels, height, width) float tensor.
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        logits = model(**inputs).logits[0]
        # Normalize over all ImageNet classes before selecting the displayed subset.
        scores, indices = logits.softmax(dim=-1).topk(top_k)

    return ClassificationResult(
        "image category",
        MODEL_ID,
        device,
        time.perf_counter() - started,
        [
            Prediction(model.config.id2label[index], score)
            for index, score in zip(indices.tolist(), scores.tolist(), strict=True)
        ],
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Classify an image with ResNet-50.", "image", top_k=DEFAULT_TOP_K)
