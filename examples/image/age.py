"""Estimate a person's age range from a cropped face with a ViT fine-tuned on FairFace.

Run: uv run python -m examples.image.age face.jpg --top-k 3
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
MODEL_ID = "nateraw/vit-age-classifier"

DEFAULT_TOP_K = 3
MAX_TOP_K = 9  # nine FairFace age ranges, from "0-2" to "more than 70"


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def analyze(image_path: str, top_k: int = DEFAULT_TOP_K) -> ClassificationResult:
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Choose between 1 and {MAX_TOP_K} age ranges.")
    started = time.perf_counter()
    image = load_rgb(image_path)
    processor, model, device = load_model()
    # FairFace training images are detected, aligned face crops; resize-to-224 of a full photo
    # would shrink the face to a few patches. The processor also normalises pixels to [-1, 1].
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        logits = model(**inputs).logits[0]
    # Age is treated as classification into 9 ranges, not regression: the model cannot say
    # "34", only how likely each bucket is. Neighbouring buckets often share the probability.
    scores, indices = logits.softmax(dim=-1).topk(top_k)
    return ClassificationResult(
        "age range",
        MODEL_ID,
        device,
        time.perf_counter() - started,
        [
            Prediction(model.config.id2label[index], score)
            for index, score in zip(indices.tolist(), scores.tolist(), strict=True)
        ],
    )


if __name__ == "__main__":
    run_single_cli(
        analyze, "Estimate an age range from a face with ViT.", "image", top_k=DEFAULT_TOP_K
    )
