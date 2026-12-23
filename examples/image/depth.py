"""Estimate relative depth from a single photo with Depth Anything V2 and colour it (near = bright).

Run: uv run python -m examples.image.depth photo.jpg --colormap inferno --output depth.png
"""

from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from core.cli import run_single_cli
from core.device import pick_device
from core.image import load_rgb
from core.result import ImageResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

COLORMAPS = ("inferno", "gray")
DEFAULT_COLORMAP = "inferno"

# A few anchor colours sampled from matplotlib's perceptually uniform "inferno" map (black ->
# purple -> orange -> pale yellow); interpolating between them avoids a matplotlib dependency.
INFERNO_ANCHORS = np.array(
    [
        [0, 0, 4],
        [40, 11, 84],
        [101, 21, 110],
        [159, 42, 99],
        [212, 72, 66],
        [245, 125, 21],
        [250, 193, 39],
        [252, 255, 164],
    ],
    dtype=np.float32,
)


def colorize(values: np.ndarray, colormap: str = DEFAULT_COLORMAP) -> np.ndarray:
    """Scale an HxW array to [0, 1] and map it to an HxWx3 uint8 image (high values bright)."""
    low, high = float(values.min()), float(values.max())
    scaled = (values - low) / (high - low) if high > low else np.zeros_like(values)
    if colormap == "gray":
        return np.repeat((scaled * 255).round().astype(np.uint8)[..., None], 3, axis=-1)
    positions = np.linspace(0.0, 1.0, len(INFERNO_ANCHORS))
    channels = [np.interp(scaled, positions, INFERNO_ANCHORS[:, c]) for c in range(3)]
    return np.stack(channels, axis=-1).round().astype(np.uint8)


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def analyze(image_path: str, colormap: str = DEFAULT_COLORMAP) -> ImageResult:
    if colormap not in COLORMAPS:
        raise ValueError(f"Choose a colour map from: {', '.join(COLORMAPS)}.")
    started = time.perf_counter()
    image = load_rgb(image_path)
    processor, model, device = load_model()
    # The processor resizes so both sides are multiples of the 14-pixel patch size (about
    # 518 px, keeping the aspect ratio) and normalises the pixels with ImageNet statistics.
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        # A DINOv2 ViT encoder turns patches into tokens; a DPT head reassembles tokens from
        # four layers into a dense map with one depth value per pixel.
        outputs = model(**inputs)
    # Resize the prediction back to the photo's (height, width).
    depth = processor.post_process_depth_estimation(
        outputs, target_sizes=[(image.height, image.width)]
    )[0]["predicted_depth"]
    # The output is *relative inverse depth* (like disparity): larger means closer, with no
    # unit. We only normalise it to 0..1 for display, so near objects come out bright.
    values = depth.float().cpu().numpy()
    picture = Image.fromarray(colorize(values, colormap))
    return ImageResult(
        MODEL_ID,
        device,
        time.perf_counter() - started,
        picture,
        summary=f"Relative depth for a {image.width}×{image.height} image: near = bright, "
        "far = dark. Values are relative, not metres.",
    )


if __name__ == "__main__":
    run_single_cli(
        analyze, "Monocular depth estimation with Depth Anything V2.", "image",
        colormap=DEFAULT_COLORMAP,
    )  # fmt: skip
