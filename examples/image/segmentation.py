"""Label every pixel of a scene (wall, sky, person, cat...) with SegFormer semantic segmentation.

Run: uv run python -m examples.image.segmentation photo.jpg --min-area 1
"""

from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
import torch
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

from core.cli import run_single_cli
from core.device import pick_device
from core.image import load_rgb
from core.result import AnnotatedImageResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "nvidia/segformer-b0-finetuned-ade-512-512"

DEFAULT_MIN_AREA = 1.0  # percent of the image
MIN_MIN_AREA = 0.0
MAX_MIN_AREA = 20.0


def class_masks(
    label_map: np.ndarray, id2label: dict[int, str], min_area: float
) -> list[tuple[np.ndarray, str]]:
    """Turn an HxW map of class ids into one 0/1 mask per class, largest first.

    Classes covering less than ``min_area`` percent of the image are dropped: they are usually
    a few stray pixels at object borders rather than real objects.
    """
    ids, counts = np.unique(label_map, return_counts=True)
    shares = counts / label_map.size * 100
    masks = []
    for class_id, share in sorted(
        zip(ids.tolist(), shares.tolist(), strict=True), key=lambda item: -item[1]
    ):
        if share >= min_area and share > 0:
            mask = (label_map == class_id).astype(np.uint8)
            masks.append((mask, f"{id2label[class_id].strip()} {share:.0f}%"))
    return masks


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def analyze(image_path: str, min_area: float = DEFAULT_MIN_AREA) -> AnnotatedImageResult:
    if not MIN_MIN_AREA <= min_area <= MAX_MIN_AREA:
        raise ValueError(f"Choose a minimum area between {MIN_MIN_AREA}% and {MAX_MIN_AREA}%.")
    started = time.perf_counter()
    image = load_rgb(image_path)
    processor, model, device = load_model()
    # The processor resizes to 512x512 (the fine-tuning resolution) and normalises the pixels.
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        # SegFormer's hierarchical transformer encoder produces feature maps at 1/4 ... 1/32
        # resolution; a light all-MLP decoder fuses them into 150 class scores per position at
        # 1/4 resolution, i.e. logits of shape (1, 150, 128, 128).
        outputs = model(**inputs)
    # Post-processing upsamples the logits back to the original (height, width) and takes the
    # argmax over the 150 ADE20K classes, so every pixel gets exactly one class id.
    label_map = processor.post_process_semantic_segmentation(
        outputs, target_sizes=[(image.height, image.width)]
    )[0]
    annotations = class_masks(label_map.cpu().numpy(), model.config.id2label, min_area)
    return AnnotatedImageResult(
        MODEL_ID,
        device,
        time.perf_counter() - started,
        image,
        annotations,
        summary=f"{len(annotations)} class(es) covering at least {min_area:g}% of the image; "
        "the percentage is each class's share of the image area.",
    )


if __name__ == "__main__":
    run_single_cli(
        analyze, "Semantic segmentation with SegFormer.", "image", min_area=DEFAULT_MIN_AREA
    )
