"""Recognise the action in a short video clip with VideoMAE, trained on Kinetics-400.

Run: uv run python -m examples.video.action clip.mp4 --top-k 5
"""

from __future__ import annotations

import time
from functools import lru_cache

import av
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, VideoMAEForVideoClassification

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "MCG-NJU/videomae-base-finetuned-kinetics"

# VideoMAE was trained on clips of exactly 16 frames; the model cannot take more or fewer.
NUM_FRAMES = 16
DEFAULT_TOP_K = 5
MAX_TOP_K = 20


def sample_frames(path: str, num_frames: int) -> list[Image.Image]:
    """Decode ``num_frames`` frames spread evenly from the first to the last frame."""
    # A 10-second clip at 30 fps has 300 frames, far more than the model's fixed 16 inputs.
    # Taking evenly spaced frames covers the whole clip, so the model sees how the action
    # unfolds; neighbouring frames would be nearly identical and show only a fraction of it.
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
    # Very short clips (or frame counts the container misreports) can yield fewer distinct
    # frames than needed: repeat the last one so the model still gets a full clip.
    return (frames + frames[-1:] * num_frames)[:num_frames]


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = VideoMAEForVideoClassification.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def analyze(video_path: str, top_k: int = DEFAULT_TOP_K) -> ClassificationResult:
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Choose between 1 and {MAX_TOP_K} actions.")
    started = time.perf_counter()
    frames = sample_frames(video_path, NUM_FRAMES)
    processor, model, device = load_model()

    # Each frame is resized and centre-cropped to 224x224 and normalised. VideoMAE then cuts
    # the clip into "tubelets" of 2 frames x 16x16 pixels: 8 x 14 x 14 = 1,568 tokens that
    # mix space and time, and every token can attend to every other one.
    inputs = processor(frames, return_tensors="pt").to(device)
    with torch.inference_mode():
        logits = model(**inputs).logits[0]
    # One softmax over the 400 Kinetics action classes turns logits into probabilities.
    probabilities = logits.softmax(-1)
    best = torch.topk(probabilities, top_k)
    predictions = [
        Prediction(model.config.id2label[index], score)
        for score, index in zip(best.values.tolist(), best.indices.tolist(), strict=True)
    ]
    return ClassificationResult(
        "action", MODEL_ID, device, time.perf_counter() - started, predictions
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Recognise the action in a video.", "video", top_k=DEFAULT_TOP_K)
