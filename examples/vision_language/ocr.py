"""Read one line of printed or handwritten text from an image with TrOCR.

Run: uv run python -m examples.vision_language.ocr line.png --style handwritten
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from core.cli import run_single_cli
from core.device import pick_device
from core.image import load_rgb
from core.result import TextResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "microsoft/trocr-small-handwritten"
PRINTED_MODEL_ID = "microsoft/trocr-small-printed"

# Two checkpoints share one architecture; they differ only in the data they were fine-tuned on
# (IAM handwriting lines versus printed receipt lines from SROIE).
MODELS = {"printed": PRINTED_MODEL_ID, "handwritten": MODEL_ID}
DEFAULT_STYLE = "handwritten"
DEFAULT_MAX_NEW_TOKENS = 48
MAX_NEW_TOKENS = 128


@lru_cache(maxsize=len(MODELS))
def load_model(model_id: str):
    device = pick_device()
    processor = TrOCRProcessor.from_pretrained(model_id)
    model = VisionEncoderDecoderModel.from_pretrained(model_id).to(device).eval()
    return processor, model, device


def analyze(
    image_path: str,
    style: str = DEFAULT_STYLE,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> TextResult:
    if style not in MODELS:
        raise ValueError(f"Text style must be one of: {', '.join(MODELS)}.")
    if not 4 <= max_new_tokens <= MAX_NEW_TOKENS:
        raise ValueError(f"Max new tokens must be between 4 and {MAX_NEW_TOKENS}.")
    started = time.perf_counter()
    model_id = MODELS[style]
    image = load_rgb(image_path)
    processor, model, device = load_model(model_id)

    # TrOCR reads ONE line of text. The whole image is squeezed to 384x384, so a page or a
    # paragraph becomes an unreadable smear: crop a single line before running it.
    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
    # Encoder: a vision transformer (DeiT) turns 16x16 patches into feature vectors.
    # Decoder: a text transformer writes word pieces one at a time while attending to those
    # patch features (cross-attention), so no separate character-detection step is needed.
    with torch.inference_mode():
        generated = model.generate(pixel_values, max_new_tokens=max_new_tokens)
    text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    return TextResult(
        model_id,
        device,
        time.perf_counter() - started,
        text,
        summary=f"Read as {style} text; {generated.shape[-1]} tokens generated.",
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Read one line of text with TrOCR.",
        "image",
        style=DEFAULT_STYLE,
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    )
