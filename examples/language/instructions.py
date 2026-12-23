"""Follow a plain-English instruction with FLAN-T5, a text-to-text model tuned on many tasks.

Run: uv run python -m examples.language.instructions "Translate to German: How old are you?"
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from core.cli import run_single_cli
from core.device import pick_device
from core.result import TextResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "google/flan-t5-small"

DEFAULT_MAX_NEW_TOKENS = 64
MAX_NEW_TOKENS = 256
DEFAULT_NUM_BEAMS = 1
MAX_BEAMS = 8
DEFAULT_TEMPERATURE = 0.0
MAX_TEMPERATURE = 2.0
# T5 uses relative positions, so longer input works, but it was trained on 512-token inputs.
MAX_INPUT_TOKENS = 512


@lru_cache(maxsize=1)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID).to(pick_device()).eval()
    return tokenizer, model


def analyze(
    instruction: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    num_beams: int = DEFAULT_NUM_BEAMS,
    temperature: float = DEFAULT_TEMPERATURE,
) -> TextResult:
    if not instruction.strip():
        raise ValueError("Enter an instruction, such as “Translate to German: Good morning”.")
    if not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
        raise ValueError(f"Max new tokens must be between 1 and {MAX_NEW_TOKENS}.")
    if not 1 <= num_beams <= MAX_BEAMS:
        raise ValueError(f"Beams must be between 1 and {MAX_BEAMS}.")
    if not 0.0 <= temperature <= MAX_TEMPERATURE:
        raise ValueError(f"Temperature must be between 0 and {MAX_TEMPERATURE}.")
    started = time.perf_counter()
    tokenizer, model = load_model()
    device = pick_device()

    # Every task is "text in, text out": the instruction itself tells FLAN-T5 what to do.
    # There is no prompt template or special task token; the tokenizer only appends </s>.
    inputs = tokenizer(
        instruction, truncation=True, max_length=MAX_INPUT_TOKENS, return_tensors="pt"
    ).to(device)

    # Temperature 0 means deterministic decoding: greedy (1 beam) or beam search.
    # Above 0 we sample from the softmax of logits / temperature, so answers vary between runs.
    sampling = temperature > 0
    generation = (
        {"do_sample": True, "temperature": temperature} if sampling else {"do_sample": False}
    )
    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, num_beams=num_beams, **generation
        )
    answer = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    mode = f"sampling at temperature {temperature:g}" if sampling else "deterministic"
    beams = "greedy" if num_beams == 1 else f"{num_beams} beams"
    note = f"{len(output_ids[0]) - 1} tokens generated, {beams}, {mode}"
    return TextResult(MODEL_ID, device, time.perf_counter() - started, answer, note)


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Follow an instruction with FLAN-T5.",
        "instruction",
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        num_beams=DEFAULT_NUM_BEAMS,
        temperature=DEFAULT_TEMPERATURE,
    )
