"""Describe an image in one sentence with GIT, a generative image-to-text transformer.

Run: uv run python -m examples.vision_language.captioning photo.jpg --num-beams 3
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from core.cli import run_single_cli
from core.device import pick_device
from core.image import load_rgb
from core.result import TextResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "microsoft/git-base-coco"

DEFAULT_MAX_NEW_TOKENS = 30
MAX_NEW_TOKENS = 60
DEFAULT_NUM_BEAMS = 3
MAX_NUM_BEAMS = 8


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    # The processor bundles two parts: a CLIP image processor (resize to 224x224, normalise)
    # and a BERT tokenizer that turns generated token ids back into words.
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def analyze(
    image_path: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    num_beams: int = DEFAULT_NUM_BEAMS,
) -> TextResult:
    if not 5 <= max_new_tokens <= MAX_NEW_TOKENS:
        raise ValueError(f"Max new tokens must be between 5 and {MAX_NEW_TOKENS}.")
    if not 1 <= num_beams <= MAX_NUM_BEAMS:
        raise ValueError(f"Beams must be between 1 and {MAX_NUM_BEAMS}.")
    started = time.perf_counter()
    image = load_rgb(image_path)
    processor, model, device = load_model()

    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
    # GIT is a decoder that reads the image patches as a prefix and then writes text one token
    # at a time, exactly like a language model continuing a prompt. With no text prompt, it
    # starts from [CLS] and writes a caption in the style of the COCO captions it was tuned on.
    # Beam search keeps `num_beams` candidate captions alive and returns the most likely one;
    # num_beams=1 is greedy decoding (always take the single most likely next token).
    with torch.inference_mode():
        generated = model.generate(
            pixel_values=pixel_values, max_new_tokens=max_new_tokens, num_beams=num_beams
        )
    caption = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    return TextResult(
        MODEL_ID,
        device,
        time.perf_counter() - started,
        caption,
        summary=f"{generated.shape[-1]} tokens generated with {num_beams} beam(s).",
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Caption an image with GIT.",
        "image",
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        num_beams=DEFAULT_NUM_BEAMS,
    )
