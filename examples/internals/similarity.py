"""Rank sentences by meaning with MiniLM sentence embeddings and cosine similarity.

Run: uv run python -m examples.internals.similarity "How do I reset my password?" "I forgot my login
Where is the station?"
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import AutoModel, AutoTokenizer

from core.cli import run_single_cli
from core.device import pick_device
from core.result import TableResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

MAX_CANDIDATES = 100
# The model was trained on inputs of up to 256 word pieces; longer sentences are truncated.
MAX_TOKENS = 256


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    return tokenizer, model, device


def embed(sentences: list[str]) -> tuple[torch.Tensor, str]:
    """Return one unit-length 384-dimensional vector per sentence."""
    tokenizer, model, device = load_model()
    batch = tokenizer(
        sentences, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
    ).to(device)
    with torch.inference_mode():
        # The encoder returns one contextual vector per token: shape (sentences, tokens, 384).
        token_vectors = model(**batch).last_hidden_state
    # Mean pooling averages the token vectors into one sentence vector. The attention mask
    # zeroes out padding tokens so short sentences in a padded batch are not diluted.
    mask = batch["attention_mask"].unsqueeze(-1).to(token_vectors.dtype)
    sentence_vectors = (token_vectors * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    # L2 normalisation puts every vector on the unit sphere, so a dot product equals the
    # cosine similarity: 1 = same direction (same meaning), 0 = unrelated.
    return torch.nn.functional.normalize(sentence_vectors, dim=-1).cpu(), device


def parse_candidates(candidates: str) -> list[str]:
    lines = [line.strip() for line in candidates.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Enter at least one candidate sentence, one per line.")
    if len(lines) > MAX_CANDIDATES:
        raise ValueError(f"Use at most {MAX_CANDIDATES} candidate sentences.")
    return lines


def analyze(query: str, candidates: str) -> TableResult:
    if not query.strip():
        raise ValueError("Enter a query sentence.")
    sentences = parse_candidates(candidates)
    started = time.perf_counter()
    # The query and the candidates go through the same encoder in one batch.
    vectors, device = embed([query.strip(), *sentences])
    scores = (vectors[1:] @ vectors[0]).tolist()
    ranked = sorted(zip(sentences, scores, strict=True), key=lambda item: item[1], reverse=True)
    return TableResult(
        MODEL_ID,
        device,
        time.perf_counter() - started,
        ["rank", "cosine similarity", "sentence"],
        [[rank, f"{score:.3f}", text] for rank, (text, score) in enumerate(ranked, start=1)],
        summary=f"{len(sentences)} sentences compared as {vectors.shape[1]}-dimensional vectors.",
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Rank sentences by similarity to a query.", "query", "candidates")
