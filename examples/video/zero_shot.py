"""Score a video clip against your own action labels with X-CLIP (zero-shot).

Run: uv run python -m examples.video.zero_shot clip.mp4 --labels "cooking, eating, dancing"
"""

from __future__ import annotations

import time
from functools import lru_cache

import av
import numpy as np
import torch
from PIL import Image
from transformers import XCLIPModel, XCLIPProcessor

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "microsoft/xclip-base-patch32"

# This checkpoint was trained on 8-frame clips.
NUM_FRAMES = 8
DEFAULT_LABELS = "eating, cooking, playing guitar, dancing, riding a bike"
MAX_LABELS = 20


def sample_frames(path: str, num_frames: int) -> list[Image.Image]:
    """Decode ``num_frames`` frames spread evenly from the first to the last frame."""
    # Evenly spaced frames cover the whole clip, so the model sees how the action unfolds;
    # neighbouring frames would be nearly identical and show only a fraction of it.
    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError("The file has no video track.")
        stream = container.streams.video[0]
        total = stream.frames or sum(1 for _ in container.decode(stream))
        if total == 0:
            raise ValueError("Could not decode any video frames.")
        wanted = set(np.linspace(0, total - 1, num_frames).round().astype(int).tolist())
        container.seek(0)
        frames = [
            frame.to_image()
            for index, frame in enumerate(container.decode(stream))
            if index in wanted
        ]
    if not frames:
        raise ValueError("Could not decode any video frames.")
    return (frames + frames[-1:] * num_frames)[:num_frames]


def parse_labels(labels: str) -> list[str]:
    names = list(dict.fromkeys(label.strip() for label in labels.split(",") if label.strip()))
    if len(names) < 2:
        raise ValueError("Enter at least two comma-separated labels.")
    if len(names) > MAX_LABELS:
        raise ValueError(f"Use at most {MAX_LABELS} labels.")
    return names


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    processor = XCLIPProcessor.from_pretrained(MODEL_ID)
    model = XCLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def analyze(video_path: str, labels: str = DEFAULT_LABELS) -> ClassificationResult:
    names = parse_labels(labels)
    started = time.perf_counter()
    frames = sample_frames(video_path, NUM_FRAMES)
    processor, model, device = load_model()

    # X-CLIP extends CLIP to video: each frame goes through a CLIP image encoder, a small
    # cross-frame transformer mixes information across time, and a text encoder embeds every
    # label. Because any text can be a label, no retraining is needed for new classes.
    inputs = processor(
        text=names, videos=frames, return_tensors="pt", padding=True, truncation=True
    ).to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    # logits_per_video holds one scaled similarity per label. The softmax makes the labels
    # compete, so the scores always add up to 100% even if none of them fits the clip.
    probabilities = outputs.logits_per_video[0].softmax(-1).tolist()
    ranked = sorted(zip(names, probabilities, strict=True), key=lambda item: item[1], reverse=True)
    return ClassificationResult(
        "action",
        MODEL_ID,
        device,
        time.perf_counter() - started,
        [Prediction(name, score) for name, score in ranked],
    )


if __name__ == "__main__":
    run_single_cli(
        analyze, "Score a video against your own labels.", "video", labels=DEFAULT_LABELS
    )
