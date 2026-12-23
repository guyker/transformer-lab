"""Transcribe speech in about 100 languages with multilingual Whisper Tiny.

Run: uv run python -m examples.audio.multilingual_transcription speech.ogg --language auto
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
MODEL_ID = "openai/whisper-tiny"

SAMPLING_RATE = 16_000
# Whisper reads 30-second windows; longer audio is transcribed window after window, which
# takes time, so the UI caps recordings at ten minutes.
MAX_SECONDS = 600
DEFAULT_LANGUAGE = "auto"
LANGUAGES = (
    "auto", "english", "hebrew", "french", "spanish", "german", "italian", "portuguese",
    "russian", "arabic", "hindi", "chinese", "japanese",
)  # fmt: skip


@lru_cache(maxsize=1)
def get_transcriber():
    return pipeline("automatic-speech-recognition", model=MODEL_ID, device=pick_device())


def analyze(
    audio_path: str,
    language: str = DEFAULT_LANGUAGE,
) -> TextResult:
    if language not in LANGUAGES:
        raise ValueError(f"Language must be one of: {', '.join(LANGUAGES)}.")
    started = time.perf_counter()
    waveform = load_audio(audio_path, SAMPLING_RATE)
    if len(waveform) > MAX_SECONDS * SAMPLING_RATE:
        raise ValueError(f"Use a recording of at most {MAX_SECONDS // 60} minutes.")

    # Whisper's decoder starts with special tokens: <|startoftranscript|> <|language|>
    # <|transcribe|>. Forcing the language token skips detection; with "auto" the model
    # predicts the language token itself from the first 30 seconds.
    generate_kwargs = {"task": "transcribe"}
    if language != "auto":
        generate_kwargs["language"] = language

    transcriber = get_transcriber()
    # return_timestamps=True enables Whisper's own long-form mode: it transcribes 30-second
    # windows in turn and uses the predicted timestamps to know where the next window starts.
    output = transcriber(
        {"raw": waveform, "sampling_rate": SAMPLING_RATE},
        return_timestamps=True,
        return_language=True,
        generate_kwargs=generate_kwargs,
    )
    detected = sorted({chunk["language"] for chunk in output["chunks"] if chunk.get("language")})
    if language == "auto":
        summary = f"Detected language: {', '.join(detected) or 'unknown'}"
    else:
        summary = f"Forced language: {language}"
    return TextResult(
        MODEL_ID,
        str(transcriber.device),
        time.perf_counter() - started,
        output["text"].strip(),
        summary,
    )


if __name__ == "__main__":
    run_single_cli(
        analyze, "Transcribe speech in many languages.", "audio", language=DEFAULT_LANGUAGE
    )
