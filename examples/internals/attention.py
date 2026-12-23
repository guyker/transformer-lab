"""Draw one of BERT's attention maps as a heatmap: which tokens each token looks at.

Run: uv run python -m examples.internals.attention "The cat sat on the mat." --layer 6 --head 0
"""

from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModel, AutoTokenizer

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ImageResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "google-bert/bert-base-uncased"

LAYERS = 12
HEADS = 12
DEFAULT_LAYER = 6
DEFAULT_HEAD = 0  # 0 averages all heads of the layer
# A 40 x 40 grid is about as much as stays readable; longer text is truncated.
MAX_TOKENS = 40
CELL = 22
FONT_SIZE = 12


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    # Fast attention kernels (SDPA) never materialise the attention matrix, so they cannot
    # return it. The "eager" implementation computes softmax(QK^T / sqrt(d)) explicitly.
    model = AutoModel.from_pretrained(MODEL_ID, attn_implementation="eager").to(device).eval()
    return tokenizer, model, device


def heatmap(weights: np.ndarray, tokens: list[str]) -> Image.Image:
    """Render an attention matrix (rows = query token, columns = key token) with labels."""
    font = ImageFont.load_default(size=FONT_SIZE)
    margin = max(int(font.getlength(token)) for token in tokens) + 10
    size = len(tokens) * CELL
    canvas = Image.new("RGB", (margin + size, margin + size), "white")

    # Each row sums to 1; scale by the row's maximum so weak rows stay visible, then map
    # 0 -> white and 1 -> dark blue.
    scaled = weights / weights.max(axis=1, keepdims=True).clip(min=1e-9)
    white, blue = np.array([255, 255, 255]), np.array([8, 48, 107])
    colours = (white + scaled[..., None] * (blue - white)).astype(np.uint8)
    grid = Image.fromarray(colours, "RGB").resize((size, size), Image.Resampling.NEAREST)
    canvas.paste(grid, (margin, margin))

    draw = ImageDraw.Draw(canvas)
    for index, token in enumerate(tokens):
        offset = margin + index * CELL + (CELL - FONT_SIZE) // 2
        draw.text((margin - 5, offset), token, fill="black", font=font, anchor="ra")
    # Column labels are drawn horizontally on a strip, then rotated to read bottom-to-top.
    strip = Image.new("RGB", (margin, size), "white")
    strip_draw = ImageDraw.Draw(strip)
    for index, token in enumerate(tokens):
        offset = index * CELL + (CELL - FONT_SIZE) // 2
        strip_draw.text((5, offset), token, fill="black", font=font)
    canvas.paste(strip.rotate(90, expand=True), (margin, 0))
    return canvas


def analyze(text: str, layer: int = DEFAULT_LAYER, head: int = DEFAULT_HEAD) -> ImageResult:
    if not text.strip():
        raise ValueError("Enter a sentence to inspect.")
    if not 1 <= layer <= LAYERS:
        raise ValueError(f"Layer must be between 1 and {LAYERS}.")
    if not 0 <= head <= HEADS:
        raise ValueError(f"Head must be between 1 and {HEADS}, or 0 for the average.")
    started = time.perf_counter()
    tokenizer, model, device = load_model()

    inputs = tokenizer(text, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(inputs.input_ids[0])
    with torch.inference_mode():
        outputs = model(**inputs.to(device), output_attentions=True)
    # outputs.attentions has one tensor per layer, shaped (batch, heads, tokens, tokens).
    # Row i is a probability distribution: how much token i mixes in from every token j when
    # building its next representation. Each of the 12 heads learns its own pattern.
    attention = outputs.attentions[layer - 1][0]
    weights = attention.mean(0) if head == 0 else attention[head - 1]
    weights = weights.float().cpu().numpy()

    # Many heads park attention on [CLS] or [SEP] when they have "nothing to do", so we report
    # the strongest link between two ordinary tokens as well.
    content = np.ones(len(tokens), dtype=bool)
    content[[0, -1]] = False
    masked = np.where(np.outer(content, content), weights, 0.0)
    np.fill_diagonal(masked, 0.0)
    query, key = np.unravel_index(masked.argmax(), masked.shape)
    head_text = "average of all heads" if head == 0 else f"head {head}"
    return ImageResult(
        MODEL_ID,
        device,
        time.perf_counter() - started,
        heatmap(weights, tokens),
        summary=f"Layer {layer}, {head_text}, {len(tokens)} tokens. Rows attend to columns; "
        f"strongest word-to-word link: {tokens[query]} → {tokens[key]} "
        f"({weights[query, key]:.0%}).",
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Draw a BERT attention map.",
        "text",
        layer=DEFAULT_LAYER,
        head=DEFAULT_HEAD,
    )
