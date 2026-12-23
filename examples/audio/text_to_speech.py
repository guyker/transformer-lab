"""Speak English text aloud with a VITS text-to-speech model from Meta's MMS project.

Run: uv run python -m examples.audio.text_to_speech "Hello from transformer lab." --output hello.wav
"""

from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
import torch
from transformers import AutoTokenizer, VitsModel

from core.cli import run_single_cli
from core.device import pick_device
from core.result import AudioResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "facebook/mms-tts-eng"

# VITS generates the whole utterance in one pass, so memory grows with the text length.
MAX_CHARACTERS = 500
DEFAULT_SPEAKING_RATE = 1.0
MIN_SPEAKING_RATE = 0.5
MAX_SPEAKING_RATE = 2.0
DEFAULT_SEED = 0
MAX_SEED = 1_000_000


@lru_cache(maxsize=1)
def get_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = VitsModel.from_pretrained(MODEL_ID).to(pick_device()).eval()
    return tokenizer, model


def analyze(
    text: str,
    speaking_rate: float = DEFAULT_SPEAKING_RATE,
    *,
    seed: int = DEFAULT_SEED,
) -> AudioResult:
    text = text.strip()
    if not text:
        raise ValueError("Enter text to speak.")
    if len(text) > MAX_CHARACTERS:
        raise ValueError(f"Use at most {MAX_CHARACTERS} characters.")
    if not MIN_SPEAKING_RATE <= speaking_rate <= MAX_SPEAKING_RATE:
        raise ValueError(
            f"Speaking rate must be between {MIN_SPEAKING_RATE} and {MAX_SPEAKING_RATE}."
        )
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"Seed must be between 0 and {MAX_SEED}.")
    started = time.perf_counter()
    tokenizer, model = get_model()

    # MMS-TTS tokenizes characters, not words: each lowercase letter or symbol is one token.
    # Characters outside the training alphabet (digits, many symbols) are dropped, so write
    # numbers as words.
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    if inputs.input_ids.shape[-1] == 0:
        raise ValueError("The text has no characters this English voice can pronounce.")

    # VITS predicts how long each character lasts; speaking_rate divides those durations,
    # so 2.0 talks twice as fast and 0.5 half as fast.
    model.speaking_rate = speaking_rate
    # Durations and voice variation are SAMPLED from noise (a stochastic duration predictor
    # and a normalising-flow decoder), so the same text sounds slightly different each run.
    # Fixing the seed makes the output reproducible.
    torch.manual_seed(seed)
    with torch.no_grad():
        # Text encoder -> durations -> flow -> HiFi-GAN vocoder, straight to a waveform.
        waveform = model(**inputs).waveform[0].cpu().numpy()

    rate = model.config.sampling_rate
    waveform = np.clip(waveform, -1.0, 1.0).astype(np.float32)
    return AudioResult(
        MODEL_ID,
        str(model.device),
        time.perf_counter() - started,
        rate,
        waveform,
        f"{len(waveform) / rate:.1f} s of speech at {rate} Hz",
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Speak English text aloud.",
        "text",
        speaking_rate=DEFAULT_SPEAKING_RATE,
        seed=DEFAULT_SEED,
    )
