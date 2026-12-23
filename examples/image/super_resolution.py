"""Upscale an image 2x with Swin2SR, a Swin-transformer super-resolution model.

Run: uv run python -m examples.image.super_resolution photo.jpg --max-side 320 --output big.png
"""

from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Swin2SRForImageSuperResolution

from core.cli import run_single_cli
from core.device import pick_device
from core.image import load_rgb
from core.result import ImageResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "caidas/swin2SR-classical-sr-x2-64"

SCALE = 2
DEFAULT_MAX_SIDE = 320
MIN_MAX_SIDE = 64
MAX_MAX_SIDE = 512


def fit_within(image: Image.Image, max_side: int) -> Image.Image:
    """Shrink ``image`` (keeping its aspect ratio) so its longer side is at most ``max_side``."""
    longest = max(image.size)
    if longest <= max_side:
        return image
    ratio = max_side / longest
    size = (max(1, round(image.width * ratio)), max(1, round(image.height * ratio)))
    return image.resize(size, Image.Resampling.LANCZOS)


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = Swin2SRForImageSuperResolution.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def analyze(image_path: str, max_side: int = DEFAULT_MAX_SIDE) -> ImageResult:
    if not MIN_MAX_SIDE <= max_side <= MAX_MAX_SIDE:
        raise ValueError(f"Choose a maximum side between {MIN_MAX_SIDE} and {MAX_MAX_SIDE} px.")
    started = time.perf_counter()
    original = load_rgb(image_path)
    # Swin attention runs over every pixel (in 8x8 windows), so memory and time grow with the
    # pixel count, and the output has 4x as many pixels. Large photos are shrunk first so the
    # 8 GB GPU (or the CPU) finishes in seconds; super-resolution is meant for small images.
    image = fit_within(original, max_side)
    processor, model, device = load_model()
    # No resizing or normalisation here: pixels are only scaled to [0, 1] and the image is
    # padded (by mirroring) so height and width are multiples of the 8-pixel window size.
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        # Swin transformer blocks refine shallow convolutional features; a pixel-shuffle layer
        # then rearranges channels into a 2x larger grid of new pixels.
        reconstruction = model(**inputs).reconstruction[0]
    # Crop away the upscaled padding, clamp to the valid range and convert to 8-bit RGB.
    pixels = reconstruction[:, : image.height * SCALE, : image.width * SCALE].clamp(0, 1)
    array = (pixels.permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)
    upscaled = Image.fromarray(array)
    resized = f"shrunk to {image.width}×{image.height}, " if image.size != original.size else ""
    return ImageResult(
        MODEL_ID,
        device,
        time.perf_counter() - started,
        upscaled,
        summary=f"Input {original.width}×{original.height}, {resized}"
        f"output {upscaled.width}×{upscaled.height} ({SCALE}x).",
    )


if __name__ == "__main__":
    run_single_cli(analyze, "2x super-resolution with Swin2SR.", "image", max_side=DEFAULT_MAX_SIDE)
