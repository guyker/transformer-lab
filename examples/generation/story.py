"""Continue a story prompt with GPT-2 and see how sampling settings change the text.

Run: uv run python -m examples.generation.story "Once upon a time, a robot" --temperature 0.8
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from core.cli import run_single_cli
from core.device import pick_device
from core.result import TextResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "openai-community/gpt2"

DEFAULT_MAX_NEW_TOKENS = 60
MAX_NEW_TOKENS = 300
DEFAULT_TEMPERATURE = 0.9
MAX_TEMPERATURE = 2.0
DEFAULT_TOP_K = 50
MAX_TOP_K = 200
DEFAULT_TOP_P = 0.95
DEFAULT_REPETITION_PENALTY = 1.2
MAX_REPETITION_PENALTY = 2.0
DEFAULT_SEED = 42
MAX_SEED = 1_000_000
# GPT-2 has 1024 learned positions, shared by the prompt and the new tokens.
CONTEXT_TOKENS = 1024


@lru_cache(maxsize=1)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(pick_device()).eval()
    return tokenizer, model


def analyze(
    prompt: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    top_k: int = DEFAULT_TOP_K,
    top_p: float = DEFAULT_TOP_P,
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
    seed: int = DEFAULT_SEED,
) -> TextResult:
    if not prompt.strip():
        raise ValueError("Enter the start of a story.")
    if not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
        raise ValueError(f"Max new tokens must be between 1 and {MAX_NEW_TOKENS}.")
    if not 0.05 <= temperature <= MAX_TEMPERATURE:
        raise ValueError(f"Temperature must be between 0.05 and {MAX_TEMPERATURE}.")
    if not 0 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Top-k must be between 0 (off) and {MAX_TOP_K}.")
    if not 0.05 <= top_p <= 1.0:
        raise ValueError("Top-p must be between 0.05 and 1.")
    if not 1.0 <= repetition_penalty <= MAX_REPETITION_PENALTY:
        raise ValueError(f"Repetition penalty must be between 1 and {MAX_REPETITION_PENALTY}.")
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"Seed must be between 0 and {MAX_SEED}.")
    started = time.perf_counter()
    tokenizer, model = load_model()
    device = pick_device()

    # GPT-2's byte-level BPE turns the prompt into token ids; a leading space is part of a token,
    # so "Once upon" and "Onceupon" look different to the model.
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_tokens = int(inputs["input_ids"].shape[1])
    if prompt_tokens + max_new_tokens > CONTEXT_TOKENS:
        raise ValueError(f"Prompt plus new tokens must fit in {CONTEXT_TOKENS} tokens.")

    # A causal language model predicts one next token at a time from everything before it.
    # Sampling knobs reshape that next-token distribution before a token is drawn:
    # - temperature divides the logits: < 1 sharpens (safer), > 1 flattens (more surprising);
    # - top_k keeps only the k most likely tokens (0 turns it off);
    # - top_p keeps the smallest set whose probabilities add up to p ("nucleus" sampling);
    # - repetition_penalty lowers the logits of tokens already used, to avoid loops.
    # The seed fixes the random draws, so the same settings give the same story.
    set_seed(seed)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            do_sample=True,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            # GPT-2 has no padding token; reusing end-of-text silences a warning.
            pad_token_id=tokenizer.eos_token_id,
        )
    new_ids = output_ids[0, prompt_tokens:]
    continuation = tokenizer.decode(new_ids, skip_special_tokens=True)
    note = f"{prompt_tokens} prompt tokens + {len(new_ids)} new tokens, seed {seed}"
    return TextResult(MODEL_ID, device, time.perf_counter() - started, prompt + continuation, note)


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Continue a story with GPT-2.",
        "prompt",
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        temperature=DEFAULT_TEMPERATURE,
        top_k=DEFAULT_TOP_K,
        top_p=DEFAULT_TOP_P,
        repetition_penalty=DEFAULT_REPETITION_PENALTY,
        seed=DEFAULT_SEED,
    )
