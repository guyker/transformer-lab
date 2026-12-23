"""Translate English into German, Hebrew, French or Spanish with Opus-MT (MarianMT) models.

Run: uv run python -m examples.language.translation "Where is the train station?" --target French
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import MarianMTModel, MarianTokenizer

from core.cli import run_single_cli
from core.device import pick_device
from core.result import TextResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "Helsinki-NLP/opus-mt-en-de"

# Opus-MT trains one small model per language pair, so each target language is its own checkpoint.
MODEL_IDS = {
    "German": MODEL_ID,
    "Hebrew": "Helsinki-NLP/opus-mt-en-he",
    "French": "Helsinki-NLP/opus-mt-en-fr",
    "Spanish": "Helsinki-NLP/opus-mt-en-es",
}
TARGETS = tuple(MODEL_IDS)
DEFAULT_TARGET = "German"
DEFAULT_NUM_BEAMS = 4
MAX_BEAMS = 8
# Marian models were trained with at most 512 tokens per sentence pair.
MAX_INPUT_TOKENS = 512


@lru_cache(maxsize=len(MODEL_IDS))
def load_model(model_id: str):
    tokenizer = MarianTokenizer.from_pretrained(model_id)
    model = MarianMTModel.from_pretrained(model_id).to(pick_device()).eval()
    return tokenizer, model


def analyze(
    text: str,
    target: str = DEFAULT_TARGET,
    num_beams: int = DEFAULT_NUM_BEAMS,
) -> TextResult:
    if not text.strip():
        raise ValueError("Enter English text to translate.")
    if target not in MODEL_IDS:
        raise ValueError(f"Target must be one of: {', '.join(TARGETS)}.")
    if not 1 <= num_beams <= MAX_BEAMS:
        raise ValueError(f"Beams must be between 1 and {MAX_BEAMS}.")
    started = time.perf_counter()
    model_id = MODEL_IDS[target]
    tokenizer, model = load_model(model_id)
    device = pick_device()

    # Translate line by line: the models were trained on sentence pairs and get worse on long
    # inputs. The lines form one padded batch; the attention mask hides the padding.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # The SentencePiece tokenizer splits English into subword pieces from the source vocabulary.
    inputs = tokenizer(
        lines, padding=True, truncation=True, max_length=MAX_INPUT_TOKENS, return_tensors="pt"
    ).to(device)

    # The encoder reads the English; the decoder generates target-language pieces one at a time,
    # with beam search keeping several candidate translations alive. The checkpoint's
    # generation_config caps the output at 512 tokens.
    with torch.no_grad():
        output_ids = model.generate(**inputs, num_beams=num_beams)
    translations = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    return TextResult(
        model_id,
        device,
        time.perf_counter() - started,
        "\n".join(translations),
        f"English -> {target}, {len(lines)} line(s)",
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Translate English text with Opus-MT.",
        "text",
        target=DEFAULT_TARGET,
        num_beams=DEFAULT_NUM_BEAMS,
    )
