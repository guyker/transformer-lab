"""Summarize English text with DistilBART, an encoder-decoder model fine-tuned on news articles.

Run: uv run python -m examples.language.summarization "Long article text ..." --max-length 80
"""

from __future__ import annotations

import re
import time
from functools import lru_cache

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from core.cli import run_single_cli
from core.device import pick_device
from core.result import TextResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "sshleifer/distilbart-cnn-12-6"

DEFAULT_MIN_LENGTH = 30
DEFAULT_MAX_LENGTH = 130
DEFAULT_NUM_BEAMS = 4
MAX_SUMMARY_TOKENS = 300
MAX_BEAMS = 8
# BART learned position embeddings for 1024 positions, so the encoder cannot read more tokens.
MAX_INPUT_TOKENS = 1024


@lru_cache(maxsize=1)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID).to(pick_device()).eval()
    return tokenizer, model


def analyze(
    text: str,
    min_length: int = DEFAULT_MIN_LENGTH,
    max_length: int = DEFAULT_MAX_LENGTH,
    num_beams: int = DEFAULT_NUM_BEAMS,
) -> TextResult:
    if not text.strip():
        raise ValueError("Enter text to summarize.")
    if not 1 <= min_length < max_length <= MAX_SUMMARY_TOKENS:
        raise ValueError(
            f"Minimum length must be below maximum length, and both at most {MAX_SUMMARY_TOKENS}."
        )
    if not 1 <= num_beams <= MAX_BEAMS:
        raise ValueError(f"Beams must be between 1 and {MAX_BEAMS}.")
    started = time.perf_counter()
    tokenizer, model = load_model()
    device = pick_device()

    # The encoder reads the whole article at once; anything past 1024 tokens is cut off,
    # so very long documents lose their ending.
    inputs = tokenizer(text, truncation=True, max_length=MAX_INPUT_TOKENS, return_tensors="pt")
    input_tokens = int(inputs["input_ids"].shape[1])
    truncated = len(tokenizer(text)["input_ids"]) > MAX_INPUT_TOKENS

    # The decoder writes the summary one token at a time, attending to the encoder's output.
    # Beam search keeps the `num_beams` most probable partial summaries at each step instead of
    # only the single best token, which usually gives more fluent, less repetitive text.
    # min_length / max_length count summary tokens (word pieces), not words.
    with torch.no_grad():
        output_ids = model.generate(
            **inputs.to(device),
            min_length=min_length,
            max_length=max_length,
            num_beams=num_beams,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    # The CNN/DailyMail training summaries had a space before full stops; tidy that up.
    summary = re.sub(r"\s+([.,;:!?])", r"\1", summary)

    # Generated ids include the decoder start and end tokens, which are not summary text.
    summary_tokens = len(tokenizer(summary, add_special_tokens=False)["input_ids"])
    ratio = input_tokens / max(summary_tokens, 1)
    note = (
        f"{len(text.split())} words -> {len(summary.split())} words; "
        f"{input_tokens} -> {summary_tokens} tokens (compression {ratio:.1f}x)"
    )
    if truncated:
        note += f"; input truncated to {MAX_INPUT_TOKENS} tokens"
    return TextResult(MODEL_ID, device, time.perf_counter() - started, summary, note)


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Summarize English text with DistilBART.",
        "text",
        min_length=DEFAULT_MIN_LENGTH,
        max_length=DEFAULT_MAX_LENGTH,
        num_beams=DEFAULT_NUM_BEAMS,
    )
