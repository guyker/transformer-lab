"""Detect and box the COCO objects in an image with YOLOS, a plain ViT turned into a detector.

Run: uv run python -m examples.image.object_detection photo.jpg --threshold 0.5
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from core.cli import run_single_cli
from core.device import pick_device
from core.image import load_rgb
from core.result import AnnotatedImageResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "hustvl/yolos-tiny"

DEFAULT_THRESHOLD = 0.5
MIN_THRESHOLD = 0.05
MAX_THRESHOLD = 0.95
DEFAULT_MAX_OBJECTS = 20
MAX_MAX_OBJECTS = 100  # YOLOS-tiny predicts a fixed set of 100 detection tokens


def pixel_box(box: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    """Round a float (x0, y0, x1, y1) box to whole pixels inside the image."""
    x0, y0, x1, y1 = box
    return (
        max(0, min(width - 1, round(x0))),
        max(0, min(height - 1, round(y0))),
        max(0, min(width - 1, round(x1))),
        max(0, min(height - 1, round(y1))),
    )


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForObjectDetection.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def analyze(
    image_path: str,
    threshold: float = DEFAULT_THRESHOLD,
    max_objects: int = DEFAULT_MAX_OBJECTS,
) -> AnnotatedImageResult:
    if not MIN_THRESHOLD <= threshold <= MAX_THRESHOLD:
        raise ValueError(f"Choose a threshold between {MIN_THRESHOLD} and {MAX_THRESHOLD}.")
    if not 1 <= max_objects <= MAX_MAX_OBJECTS:
        raise ValueError(f"Choose between 1 and {MAX_MAX_OBJECTS} objects.")
    started = time.perf_counter()
    image = load_rgb(image_path)
    processor, model, device = load_model()
    # The processor resizes (shortest edge ~512 for the tiny model) and normalises the pixels.
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        # YOLOS appends 100 learnable [DET] tokens to the patch tokens. After the encoder each
        # [DET] token predicts one class (91 COCO ids + "no object") and one box.
        outputs = model(**inputs)
    # Post-processing softmaxes each [DET] token's class logits, drops "no object" and scores
    # below the threshold, and rescales the normalised (cx, cy, w, h) boxes to (x0, y0, x1, y1)
    # pixels of the original image (target size is (height, width)).
    detections = processor.post_process_object_detection(
        outputs, threshold=threshold, target_sizes=[(image.height, image.width)]
    )[0]
    found = sorted(
        zip(
            detections["scores"].tolist(),
            detections["labels"].tolist(),
            detections["boxes"].tolist(),
            strict=True,
        ),
        key=lambda item: -item[0],
    )[:max_objects]
    annotations = [
        (pixel_box(box, image.width, image.height), f"{model.config.id2label[label]} {score:.0%}")
        for score, label, box in found
    ]
    return AnnotatedImageResult(
        MODEL_ID,
        device,
        time.perf_counter() - started,
        image,
        annotations,
        summary=f"{len(annotations)} object(s) at or above {threshold:.0%} confidence.",
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Detect COCO objects with YOLOS.",
        "image",
        threshold=DEFAULT_THRESHOLD,
        max_objects=DEFAULT_MAX_OBJECTS,
    )
