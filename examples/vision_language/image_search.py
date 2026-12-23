"""Rank your images by how well they match a text query, with CLIP.

Run: uv run python -m examples.vision_language.image_search "cat.jpg,dog.jpg" "a sleeping cat"
"""

from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path

import torch
from transformers import CLIPModel, CLIPProcessor

from core.cli import run_single_cli
from core.device import pick_device
from core.image import load_rgb
from core.result import GalleryResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "openai/clip-vit-base-patch32"

MAX_IMAGES = 24


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def image_paths(images: list[str] | str) -> list[str]:
    """Accept a list of paths (from the UI) or one comma-separated string (from the CLI)."""
    paths = images.split(",") if isinstance(images, str) else list(images)
    paths = [str(path).strip() for path in paths if str(path).strip()]
    if not paths:
        raise ValueError("Add at least one image to search.")
    if len(paths) > MAX_IMAGES:
        raise ValueError(f"Search at most {MAX_IMAGES} images at a time.")
    return paths


def analyze(images: list[str] | str, query: str) -> GalleryResult:
    if not query.strip():
        raise ValueError("Describe what you are looking for.")
    paths = image_paths(images)
    started = time.perf_counter()
    pictures = [load_rgb(path) for path in paths]
    processor, model, device = load_model()

    # CLIP has two separate encoders trained together on 400 M image/caption pairs: one for
    # images, one for text. Both map into the same 512-dimensional space, where a photo and a
    # sentence describing it land close together. CLIP's text encoder reads at most 77 tokens.
    inputs = processor(
        text=[query.strip()], images=pictures, return_tensors="pt", padding=True, truncation=True
    ).to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    # text_embeds / image_embeds are already normalised to unit length, so their dot product
    # is the cosine similarity (-1 to 1). CLIP scores usually sit between 0.15 and 0.35;
    # what matters is the ranking, not the absolute value.
    similarities = (outputs.image_embeds @ outputs.text_embeds.T).squeeze(-1).tolist()

    ranked = sorted(zip(paths, similarities, strict=True), key=lambda item: item[1], reverse=True)
    items = [
        (path, f"{rank}. {Path(path).name}  {score:.3f}")
        for rank, (path, score) in enumerate(ranked, start=1)
    ]
    return GalleryResult(
        MODEL_ID,
        device,
        time.perf_counter() - started,
        items,
        summary=f"Best match: {Path(ranked[0][0]).name} (cosine similarity {ranked[0][1]:.3f}).",
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Rank images by a text query with CLIP.", "images", "query")
