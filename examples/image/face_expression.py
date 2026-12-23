"""Recognise the facial expression (happy, sad, angry...) on a cropped face with a fine-tuned ViT.

Run: uv run python -m examples.image.face_expression face.jpg --top-k 3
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
MODEL_ID = "trpakov/vit-face-expression"

DEFAULT_TOP_K = 3
MAX_TOP_K = 7  # the model knows exactly seven FER2013 expressions


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def analyze(image_path: str, top_k: int = DEFAULT_TOP_K) -> ClassificationResult:
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Choose between 1 and {MAX_TOP_K} expressions.")
    started = time.perf_counter()
    image = load_rgb(image_path)
    processor, model, device = load_model()
    # The model was fine-tuned on FER2013: tight, centred face crops. The processor squashes the
    # whole picture to 224x224, so a face that fills only a corner of a photo becomes a few
    # patches and the prediction is mostly about the background. Crop to the face first.
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        # ViT reads 196 patches (16x16 pixels) as tokens; the [CLS] token feeds a 7-way head.
        logits = model(**inputs).logits[0]
    # Softmax over all seven expressions so the scores add up to 100%, then keep the top-k.
    scores, indices = logits.softmax(dim=-1).topk(top_k)
    return ClassificationResult(
        "facial expression",
        MODEL_ID,
        device,
        time.perf_counter() - started,
        [
            Prediction(model.config.id2label[index], score)
            for index, score in zip(indices.tolist(), scores.tolist(), strict=True)
        ],
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Recognise a facial expression with ViT.", "image", top_k=DEFAULT_TOP_K)
