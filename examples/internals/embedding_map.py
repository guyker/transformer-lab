"""Map words or sentences to 2-D points with MiniLM embeddings and PCA, so similar ones cluster.

Run: uv run python -m examples.internals.embedding_map "fruit: apple
fruit: banana
animal: dog
animal: cat"
"""

from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from core.cli import run_single_cli
from core.device import pick_device
from core.result import PlotResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

MIN_ITEMS = 3
MAX_ITEMS = 200
MAX_TOKENS = 256
NO_GROUP = "(no group)"
# Longer text before a colon is treated as part of the sentence, not as a group name.
MAX_GROUP_CHARACTERS = 30


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    return tokenizer, model, device


def parse_items(text: str) -> list[tuple[str, str]]:
    """Read one item per line; an optional "group: text" prefix colours the point."""
    items = []
    for line in text.splitlines():
        group, separator, rest = line.partition(":")
        if separator and 0 < len(group.strip()) <= MAX_GROUP_CHARACTERS and rest.strip():
            items.append((group.strip(), rest.strip()))
        elif line.strip():
            items.append((NO_GROUP, line.strip()))
    if len(items) < MIN_ITEMS:
        raise ValueError(f"Enter at least {MIN_ITEMS} words or sentences, one per line.")
    if len(items) > MAX_ITEMS:
        raise ValueError(f"Use at most {MAX_ITEMS} lines.")
    return items


def project_2d(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PCA: return 2-D coordinates and the share of variance each of the two axes explains."""
    # Centre the cloud of points, then the singular value decomposition finds the directions
    # along which the points spread out most. The first two give the "flattest" 2-D view of
    # the 384-D cloud; everything along the remaining 382 directions is dropped.
    centred = vectors - vectors.mean(axis=0)
    u, s, _ = np.linalg.svd(centred, full_matrices=False)
    variance = s**2 / max(float((s**2).sum()), 1e-12)
    return u[:, :2] * s[:2], variance[:2]


def analyze(items: str) -> PlotResult:
    parsed = parse_items(items)
    started = time.perf_counter()
    tokenizer, model, device = load_model()
    batch = tokenizer(
        [text for _, text in parsed],
        padding=True,
        truncation=True,
        max_length=MAX_TOKENS,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        token_vectors = model(**batch).last_hidden_state
    # Mean-pool the token vectors (ignoring padding) and normalise to unit length: the same
    # recipe the model was trained with, so distances between points reflect meaning.
    mask = batch["attention_mask"].unsqueeze(-1).to(token_vectors.dtype)
    vectors = (token_vectors * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    vectors = torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()

    points, variance = project_2d(vectors.astype(np.float64))
    rows = [
        {"x": round(float(x), 4), "y": round(float(y), 4), "group": group, "text": text}
        for (group, text), (x, y) in zip(parsed, points, strict=True)
    ]
    return PlotResult(
        MODEL_ID,
        device,
        time.perf_counter() - started,
        rows,
        x="x",
        y="y",
        series="group",
        summary=f"{len(rows)} points; the two axes keep {variance.sum():.0%} of the variance "
        f"({variance[0]:.0%} + {variance[1]:.0%}) of the {vectors.shape[1]}-D embeddings.",
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Plot sentence embeddings in 2-D.", "items")
