"""Chat with SmolLM2-360M-Instruct: a system prompt and a message, formatted by a chat template.

Run: uv run python -m examples.generation.chat "Give me three cooking tips." --temperature 0.5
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
MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"

DEFAULT_SYSTEM_PROMPT = "You are a helpful, friendly assistant. Answer briefly."
DEFAULT_MAX_NEW_TOKENS = 200
MAX_NEW_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.5
MAX_TEMPERATURE = 1.5
DEFAULT_SEED = 42
MAX_SEED = 1_000_000


@lru_cache(maxsize=1)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(pick_device()).eval()
    return tokenizer, model


def build_prompt(tokenizer, system_prompt: str, message: str) -> str:
    """Render the conversation as the exact text the model was fine-tuned on."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": message},
    ]
    # The chat template (a Jinja template stored with the tokenizer) wraps each turn in special
    # tokens; for SmolLM2 these are <|im_start|>role ... <|im_end|> (the ChatML format).
    # add_generation_prompt appends "<|im_start|>assistant", so the model's next tokens are the
    # assistant's reply rather than a continuation of the user's text.
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def analyze(
    message: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int = DEFAULT_SEED,
) -> TextResult:
    if not message.strip():
        raise ValueError("Enter a message for the assistant.")
    if not system_prompt.strip():
        raise ValueError("The system prompt cannot be empty.")
    if not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
        raise ValueError(f"Max new tokens must be between 1 and {MAX_NEW_TOKENS}.")
    if not 0.0 <= temperature <= MAX_TEMPERATURE:
        raise ValueError(f"Temperature must be between 0 and {MAX_TEMPERATURE}.")
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"Seed must be between 0 and {MAX_SEED}.")
    started = time.perf_counter()
    tokenizer, model = load_model()
    device = pick_device()

    prompt = build_prompt(tokenizer, system_prompt.strip(), message.strip())
    # The template already contains the special tokens, so do not let the tokenizer add more.
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    prompt_tokens = int(inputs["input_ids"].shape[1])

    # Temperature 0 means greedy decoding (always the most likely token); otherwise sample.
    # Generation stops at <|im_end|>, the end-of-turn token the model learned to emit.
    # The checkpoint's generation_config may enable sampling by default, so say it explicitly.
    sampling = temperature > 0
    generation = (
        {"do_sample": True, "temperature": temperature} if sampling else {"do_sample": False}
    )
    set_seed(seed)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            **generation,
        )
    # The output repeats the prompt; keep only the new tokens and drop the end-of-turn marker.
    new_ids = output_ids[0, prompt_tokens:]
    reply = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    stopped = "end of turn" if new_ids[-1] == tokenizer.eos_token_id else "token limit"
    note = f"{prompt_tokens} prompt tokens (with template) -> {len(new_ids)} new tokens; {stopped}"
    return TextResult(MODEL_ID, device, time.perf_counter() - started, reply, note)


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Chat with SmolLM2-360M-Instruct.",
        "message",
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        temperature=DEFAULT_TEMPERATURE,
        seed=DEFAULT_SEED,
    )
