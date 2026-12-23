"""Transcribe up to 30 seconds of English speech with Whisper Tiny.

Run: uv run python -m examples.audio.speech_transcription speech.wav --max-new-tokens 192
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import pipeline

from core.audio import load_audio
from core.cli import run_single_cli
from core.device import pick_device
from core.result import TextResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "openai/whisper-tiny.en"

DEFAULT_MAX_NEW_TOKENS = 128
MAX_NEW_TOKENS = 256


@lru_cache(maxsize=1)
def get_transcriber():
    return pipeline("automatic-speech-recognition", model=MODEL_ID, device=pick_device())


def analyze(
    audio_path: str,
    *,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> TextResult:
    if not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
        raise ValueError(f"The output token limit must be between 1 and {MAX_NEW_TOKENS}.")
    started = time.perf_counter()
    sampling_rate = 16_000
    waveform = load_audio(audio_path, sampling_rate)
    # Stay in Whisper's short-form mode; do not silently discard the end of long recordings.
    if len(waveform) > 30 * sampling_rate:
        raise ValueError("Use an English speech clip of at most 30 seconds.")

    transcriber = get_transcriber()
    # Whisper turns the waveform into log-Mel features and generates tokens, not label scores.
    output = transcriber(
        {"raw": waveform, "sampling_rate": sampling_rate},
        generate_kwargs={"max_new_tokens": max_new_tokens},
    )
    return TextResult(
        MODEL_ID,
        str(transcriber.device),
        time.perf_counter() - started,
        output["text"].strip(),
    )


if __name__ == "__main__":
    run_single_cli(
        analyze, "Transcribe short English speech.", "audio", max_new_tokens=DEFAULT_MAX_NEW_TOKENS
    )
