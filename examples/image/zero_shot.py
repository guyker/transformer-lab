"""Classify an image against your own text labels with CLIP (zero-shot: no training on them).

Run: uv run python -m examples.image.zero_shot photo.jpg --labels "cat, dog, car"
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import AutoModel, AutoProcessor

from core.cli import run_single_cli
from core.device import pick_device
from core.image import load_rgb
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "openai/clip-vit-base-patch32"

DEFAULT_LABELS = "cat, dog, remote control, couch, bird"
DEFAULT_PROMPT_TEMPLATE = "a photo of a {}."
MAX_LABELS = 20


def parse_labels(labels: str) -> list[str]:
    """Split comma-separated labels, dropping blanks and repeats but keeping their order."""
    parsed = list(dict.fromkeys(label.strip() for label in labels.split(",") if label.strip()))
    if len(parsed) < 2:
        raise ValueError("Enter at least two comma-separated labels, e.g. 'cat, dog'.")
    if len(parsed) > MAX_LABELS:
        raise ValueError(f"Enter at most {MAX_LABELS} labels.")
    return parsed


def build_prompts(labels: list[str], prompt_template: str) -> list[str]:
    if prompt_template.count("{}") != 1:
        raise ValueError(
            "The prompt template must contain {} exactly once, e.g. 'a photo of a {}.'"
        )
    return [prompt_template.replace("{}", label) for label in labels]


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def analyze(
    image_path: str,
    labels: str = DEFAULT_LABELS,
    prompt_template: str = DEFAULT_PROMPT_TEMPLATE,
) -> ClassificationResult:
    candidates = parse_labels(labels)
    # CLIP was trained on captions, not bare words; wrapping a label in a sentence such as
    # "a photo of a cat." matches its training text better and usually improves accuracy.
    prompts = build_prompts(candidates, prompt_template)
    started = time.perf_counter()
    image = load_rgb(image_path)
    processor, model, device = load_model()
    # One call prepares both towers: the image becomes a 224x224 pixel tensor and the prompts
    # become padded token ids (CLIP's text encoder reads at most 77 tokens).
    inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True).to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    # CLIP is contrastive: a ViT image encoder and a text transformer each project into the same
    # 512-dimensional space, trained so matching image/caption pairs point the same way.
    # image_embeds and text_embeds are already L2-normalised, so a dot product is a cosine.
    cosine = outputs.image_embeds @ outputs.text_embeds.T
    # Cosines differ only slightly (e.g. 0.20 vs 0.28). The learned logit scale (temperature,
    # about 100) stretches them so softmax gives a confident distribution over *these* labels.
    logit_scale = model.logit_scale.exp()
    probabilities = (logit_scale * cosine)[0].softmax(dim=-1)
    ranked = sorted(zip(candidates, probabilities.tolist(), strict=True), key=lambda pair: -pair[1])
    return ClassificationResult(
        "best matching label",
        MODEL_ID,
        device,
        time.perf_counter() - started,
        [Prediction(label, score) for label, score in ranked],
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Zero-shot image classification with CLIP.",
        "image",
        labels=DEFAULT_LABELS,
        prompt_template=DEFAULT_PROMPT_TEMPLATE,
    )
