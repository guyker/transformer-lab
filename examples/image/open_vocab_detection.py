"""Find objects described in free text ("cat, remote control") with OWL-ViT.

Run: uv run python -m examples.image.open_vocab_detection photo.jpg --queries "cat, remote control"
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import AutoProcessor, OwlViTForObjectDetection

from core.cli import run_single_cli
from core.device import pick_device
from core.image import load_rgb
from core.result import AnnotatedImageResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "google/owlvit-base-patch32"

DEFAULT_QUERIES = "cat, remote control"
DEFAULT_THRESHOLD = 0.1
MIN_THRESHOLD = 0.01
MAX_THRESHOLD = 0.95
MAX_QUERIES = 10
MAX_OBJECTS = 50


def parse_queries(queries: str) -> list[str]:
    """Split comma-separated object descriptions, dropping blanks and repeats."""
    parsed = list(dict.fromkeys(query.strip() for query in queries.split(",") if query.strip()))
    if not parsed:
        raise ValueError("Describe at least one object to find, e.g. 'cat, remote control'.")
    if len(parsed) > MAX_QUERIES:
        raise ValueError(f"Enter at most {MAX_QUERIES} comma-separated queries.")
    return parsed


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
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = OwlViTForObjectDetection.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def analyze(
    image_path: str,
    queries: str = DEFAULT_QUERIES,
    threshold: float = DEFAULT_THRESHOLD,
) -> AnnotatedImageResult:
    names = parse_queries(queries)
    if not MIN_THRESHOLD <= threshold <= MAX_THRESHOLD:
        raise ValueError(f"Choose a threshold between {MIN_THRESHOLD} and {MAX_THRESHOLD}.")
    started = time.perf_counter()
    image = load_rgb(image_path)
    processor, model, device = load_model()
    # Like CLIP, OWL-ViT has a text tower and an image tower. Queries are phrased as captions
    # ("a photo of a cat") because that is the text style the towers were pre-trained on.
    # The text encoder accepts at most 16 tokens per query, so keep descriptions short.
    prompts = [[f"a photo of a {name}" for name in names]]
    inputs = processor(text=prompts, images=image, return_tensors="pt", truncation=True)
    inputs = inputs.to(device)
    with torch.inference_mode():
        # Every one of the 576 image patches (a 24x24 grid of 32x32 px over the 768x768 input)
        # predicts a box, and an embedding that is compared with each query embedding. No class
        # list is built in: the "classes" are whatever text you type (open vocabulary).
        outputs = model(**inputs)
    # For each patch, keep its best-matching query; a sigmoid turns the similarity into a
    # score, and patches below the threshold are dropped. Scores are much lower than for a
    # closed-set detector, so a threshold around 0.1 is normal. Boxes are scaled to pixels.
    result = processor.post_process_grounded_object_detection(
        outputs, threshold=threshold, target_sizes=[(image.height, image.width)]
    )[0]
    found = sorted(
        zip(
            result["scores"].tolist(), result["labels"].tolist(), result["boxes"].tolist(),
            strict=True,
        ),
        key=lambda item: -item[0],
    )[:MAX_OBJECTS]  # fmt: skip
    annotations = [
        (pixel_box(box, image.width, image.height), f"{names[label]} {score:.0%}")
        for score, label, box in found
    ]
    return AnnotatedImageResult(
        MODEL_ID,
        device,
        time.perf_counter() - started,
        image,
        annotations,
        summary=f"{len(annotations)} match(es) for {', '.join(names)} at or above {threshold:.0%}.",
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Open-vocabulary object detection with OWL-ViT.",
        "image",
        queries=DEFAULT_QUERIES,
        threshold=DEFAULT_THRESHOLD,
    )
