"""Predict a hidden amino acid in a protein sequence with ESM-2, a protein language model.

Run: uv run python -m examples.science.protein_fill_mask "MKTAYIAKQR<mask>ISFVKSHFSRQ"
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import pipeline

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "facebook/esm2_t6_8M_UR50D"

AMINO_ACIDS = {
    "A": "alanine", "R": "arginine", "N": "asparagine", "D": "aspartate", "C": "cysteine",
    "Q": "glutamine", "E": "glutamate", "G": "glycine", "H": "histidine", "I": "isoleucine",
    "L": "leucine", "K": "lysine", "M": "methionine", "F": "phenylalanine", "P": "proline",
    "S": "serine", "T": "threonine", "W": "tryptophan", "Y": "tyrosine", "V": "valine",
}  # fmt: skip
DEFAULT_TOP_K = 5
MAX_LENGTH = 1000


@lru_cache(maxsize=1)
def get_filler():
    return pipeline("fill-mask", model=MODEL_ID, device=pick_device())


def analyze(sequence: str, top_k: int = DEFAULT_TOP_K) -> ClassificationResult:
    if not 1 <= top_k <= len(AMINO_ACIDS):
        raise ValueError(f"Choose between 1 and {len(AMINO_ACIDS)} amino acids.")
    filler = get_filler()
    # Proteins are written as strings of one-letter amino-acid codes. ESM-2 uses one token per
    # letter, so "the vocabulary" is just the 20 amino acids plus a few special tokens.
    sequence = "".join(sequence.split()).upper().replace("<MASK>", "_")
    if sequence.count("_") != 1:
        raise ValueError("Mark exactly one position with <mask> or _.")
    if len(sequence) > MAX_LENGTH:
        raise ValueError(f"Use a sequence of at most {MAX_LENGTH} residues.")
    unknown = set(sequence) - set(AMINO_ACIDS) - {"_", "X"}
    if unknown:
        raise ValueError(f"Not amino-acid codes: {', '.join(sorted(unknown))}.")
    started = time.perf_counter()
    # Like BERT on sentences, ESM-2 was trained by hiding residues in millions of natural
    # proteins (UniRef50) and predicting them. To do that well it must learn which residues fit
    # a position: evolution, structure and chemistry are captured without any labels.
    candidates = filler(sequence.replace("_", filler.tokenizer.mask_token), top_k=top_k + 5)
    # Keep real amino acids only (special tokens like <cls> can appear among the candidates).
    predictions = [
        Prediction(f"{item['token_str']} ({AMINO_ACIDS[item['token_str']]})", item["score"])
        for item in candidates
        if item["token_str"] in AMINO_ACIDS
    ][:top_k]
    return ClassificationResult(
        "amino acid", MODEL_ID, str(filler.device), time.perf_counter() - started, predictions
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Fill a masked amino acid.", "sequence", top_k=DEFAULT_TOP_K)
