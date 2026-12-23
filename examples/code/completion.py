"""Complete Python code with CodeGen, a causal language model trained on code.

Run: uv run python -m examples.code.completion "def fibonacci(n):" --max-new-tokens 64
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.cli import run_single_cli
from core.device import pick_device
from core.result import TextResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "Salesforce/codegen-350M-mono"

DEFAULT_MAX_NEW_TOKENS = 64
MAX_NEW_TOKENS = 256
DEFAULT_TEMPERATURE = 0.0
DEFAULT_SEED = 0
# Stop when the model starts a new top-level block, so it completes ONE function.
STOP_AT = ("\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#")


@lru_cache(maxsize=1)
def get_model():
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(device).eval()
    return tokenizer, model, device


def analyze(
    prompt: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int = DEFAULT_SEED,
) -> TextResult:
    if not prompt.strip():
        raise ValueError("Write the start of some Python code.")
    if not 1 <= max_new_tokens <= MAX_NEW_TOKENS or not 0.0 <= temperature <= 2.0:
        raise ValueError(f"Use 1-{MAX_NEW_TOKENS} new tokens and a temperature from 0 to 2.")
    started = time.perf_counter()
    tokenizer, model, device = get_model()
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    torch.manual_seed(seed)  # makes sampling (temperature > 0) repeatable
    # A causal LM predicts one next token at a time from everything to its left, appends it, and
    # repeats. Temperature 0 means greedy: always the single most likely token (deterministic).
    # Above 0, the next token is sampled; higher temperature flattens the distribution.
    sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {}
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            **sampling,
        )
    # The output contains the prompt tokens followed by the new ones; decode only the new part.
    new_tokens = output[0, inputs["input_ids"].shape[1] :]
    completion = tokenizer.decode(new_tokens, skip_special_tokens=True)
    # The model does not know where "done" is; cut at the next top-level statement.
    cuts = [completion.find(marker) for marker in STOP_AT if marker in completion]
    if cuts:
        completion = completion[: min(cuts)]
    return TextResult(
        MODEL_ID,
        device,
        time.perf_counter() - started,
        prompt + completion,
        f"prompt: {inputs['input_ids'].shape[1]} tokens, generated: {len(new_tokens)} tokens",
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Complete Python code.",
        "prompt",
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        temperature=DEFAULT_TEMPERATURE,
        seed=DEFAULT_SEED,
    )
