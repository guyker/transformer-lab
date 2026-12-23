"""See how temperature, top-k and top-p reshape GPT-2's next-token distribution before sampling.

Run: uv run python -m examples.internals.sampling "Once upon a time" --temperature 0.7 --top-p 0.9
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.cli import run_single_cli
from core.device import pick_device
from core.result import TableResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "openai-community/gpt2"

DEFAULT_TEMPERATURE = 0.8
MIN_TEMPERATURE = 0.05
MAX_TEMPERATURE = 2.0
DEFAULT_TOP_K = 50  # 0 switches top-k off
MAX_TOP_K = 1000
DEFAULT_TOP_P = 0.9  # 1.0 switches top-p off
DEFAULT_ROWS = 20
MAX_ROWS = 100
MAX_PROMPT_TOKENS = 1024


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(device).eval()
    return tokenizer, model, device


def readable(token: str) -> str:
    return token.replace(" ", "␣").replace("\n", "↵").replace("\t", "⇥") or "(empty)"


def filter_distribution(
    logits: torch.Tensor, temperature: float, top_k: int, top_p: float
) -> dict[str, torch.Tensor]:
    """Apply the three knobs in the same order as ``model.generate`` and keep every stage."""
    raw = logits.softmax(-1)
    # 1. Temperature divides every logit before the softmax. Below 1 it sharpens the
    #    distribution (the favourite gets even more likely); above 1 it flattens it.
    #    It never changes the ranking, only how much probability the tail receives.
    tempered = (logits / temperature).softmax(-1)
    # 2. Top-k keeps only the k most likely tokens and discards the rest of the vocabulary.
    keep_k = torch.ones_like(tempered, dtype=torch.bool)
    if top_k > 0:
        keep_k[:] = False
        keep_k[torch.topk(tempered, min(top_k, tempered.numel())).indices] = True
    # 3. Top-p ("nucleus") renormalises the survivors, sorts them, and keeps the smallest set
    #    whose probabilities add up to at least p. Unlike top-k, the set grows when the model is
    #    unsure and shrinks when it is confident. The most likely token is always kept.
    after_k = torch.where(keep_k, tempered, 0.0)
    after_k = after_k / after_k.sum()
    order = torch.argsort(after_k, descending=True)
    before = torch.cumsum(after_k[order], 0) - after_k[order]
    keep_p = torch.zeros_like(keep_k)
    keep_p[order[(before < top_p) & keep_k[order]]] = True
    keep_p[order[0]] = True
    # Sampling then draws from what survives, renormalised so it adds up to 1 again.
    final = torch.where(keep_p, tempered, 0.0)
    final = final / final.sum()
    return {"raw": raw, "tempered": tempered, "keep_k": keep_k, "keep_p": keep_p, "final": final}


def analyze(
    prompt: str,
    temperature: float = DEFAULT_TEMPERATURE,
    top_k: int = DEFAULT_TOP_K,
    top_p: float = DEFAULT_TOP_P,
    rows: int = DEFAULT_ROWS,
) -> TableResult:
    if not prompt.strip():
        raise ValueError("Enter a prompt to continue.")
    if not MIN_TEMPERATURE <= temperature <= MAX_TEMPERATURE:
        raise ValueError(f"Temperature must be between {MIN_TEMPERATURE} and {MAX_TEMPERATURE}.")
    if not 0 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Top-k must be between 0 (off) and {MAX_TOP_K}.")
    if not 0 < top_p <= 1:
        raise ValueError("Top-p must be greater than 0 and at most 1.")
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"Rows must be between 1 and {MAX_ROWS}.")
    started = time.perf_counter()
    tokenizer, model, device = load_model()

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids[:, -MAX_PROMPT_TOKENS:]
    with torch.inference_mode():
        # Only the last position's logits matter: they score every possible next token.
        logits = model(input_ids.to(device)).logits[0, -1].float().cpu()
    stages = filter_distribution(logits, temperature, top_k, top_p)

    table = []
    for index in torch.argsort(stages["raw"], descending=True)[:rows].tolist():
        table.append(
            [
                readable(tokenizer.decode([index])),
                f"{stages['raw'][index].item():.2%}",
                f"{stages['tempered'][index].item():.2%}",
                "yes" if stages["keep_k"][index] else "no",
                "yes" if stages["keep_p"][index] else "no",
                f"{stages['final'][index].item():.2%}",
            ]
        )
    kept_k = int(stages["keep_k"].sum())
    kept_p = int(stages["keep_p"].sum())
    return TableResult(
        MODEL_ID,
        device,
        time.perf_counter() - started,
        ["token", "raw prob", "after temperature", "kept by top-k", "kept by top-p", "final prob"],
        table,
        summary=f"Vocabulary {logits.numel():,} → top-k keeps {kept_k:,} → top-p keeps {kept_p:,}; "
        f"the next token would be sampled from those {kept_p:,}.",
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Show how sampling settings reshape the next-token distribution.",
        "prompt",
        temperature=DEFAULT_TEMPERATURE,
        top_k=DEFAULT_TOP_K,
        top_p=DEFAULT_TOP_P,
        rows=DEFAULT_ROWS,
    )
