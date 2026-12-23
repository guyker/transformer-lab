"""Predict a hidden part of a molecule written in SMILES with ChemBERTa.

Run: uv run python -m examples.science.molecule_fill_mask "CC(=O)Oc1ccccc1C(=O)<mask>"
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import pipeline

from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "seyonec/ChemBERTa-zinc-base-v1"

DEFAULT_TOP_K = 5
MAX_TOP_K = 20


@lru_cache(maxsize=1)
def get_filler():
    return pipeline("fill-mask", model=MODEL_ID, device=pick_device())


def analyze(smiles: str, top_k: int = DEFAULT_TOP_K) -> ClassificationResult:
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Choose between 1 and {MAX_TOP_K} candidates.")
    smiles = "".join(smiles.split())
    filler = get_filler()
    # "_" is accepted as an easy-to-type stand-in for the model's mask token.
    smiles = smiles.replace("_", filler.tokenizer.mask_token)
    if smiles.count(filler.tokenizer.mask_token) != 1:
        raise ValueError("Mark exactly one position with <mask> or _.")
    started = time.perf_counter()
    # SMILES writes a molecule as text: atoms (C, O, N), bonds (=, #), branches in brackets and
    # ring closures as digits ("c1ccccc1" is benzene). ChemBERTa's BPE tokenizer was learned on
    # 100k molecules from ZINC, so common fragments such as "O)" may be a single token.
    # It was pre-trained with masked language modelling, like RoBERTa on English text.
    candidates = filler(smiles, top_k=top_k)
    predictions = [
        Prediction(
            # Show each candidate token and the full SMILES it produces.
            f"{item['token_str'].strip() or repr(item['token_str'])}  ->  {item['sequence']}",
            item["score"],
        )
        for item in candidates
    ]
    return ClassificationResult(
        "fragment", MODEL_ID, str(filler.device), time.perf_counter() - started, predictions
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Fill a masked SMILES token.", "smiles", top_k=DEFAULT_TOP_K)
