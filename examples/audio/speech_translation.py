"""Translate speech in any of Whisper's languages into English text.

Run: uv run python -m examples.audio.speech_translation speech.ogg --source-language auto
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
# Longer audio is translated one 30-second window at a time; ten minutes keeps the UI responsive.
MAX_SECONDS = 600
DEFAULT_SOURCE_LANGUAGE = "auto"
SOURCE_LANGUAGES = (
    "auto", "hebrew", "french", "spanish", "german", "italian", "portuguese", "russian",
    "arabic", "hindi", "chinese", "japanese", "english",
)  # fmt: skip


@lru_cache(maxsize=1)
def get_translator():
    return pipeline("automatic-speech-recognition", model=MODEL_ID, device=pick_device())


def analyze(
    audio_path: str,
    source_language: str = DEFAULT_SOURCE_LANGUAGE,
) -> TextResult:
    if source_language not in SOURCE_LANGUAGES:
        raise ValueError(f"Source language must be one of: {', '.join(SOURCE_LANGUAGES)}.")
    started = time.perf_counter()
    waveform = load_audio(audio_path, SAMPLING_RATE)
    if len(waveform) > MAX_SECONDS * SAMPLING_RATE:
        raise ValueError(f"Use a recording of at most {MAX_SECONDS // 60} minutes.")

    # The same weights transcribe or translate: the <|translate|> task token (instead of
    # <|transcribe|>) tells the decoder to write English, whatever language it hears.
    # Whisper only translates INTO English; there is no token for other target languages.
    generate_kwargs = {"task": "translate"}
    if source_language != "auto":
        # The language token names the SOURCE language the decoder should expect.
        generate_kwargs["language"] = source_language

    translator = get_translator()
    # return_timestamps=True turns on Whisper's long-form mode for audio over 30 seconds.
    output = translator(
        {"raw": waveform, "sampling_rate": SAMPLING_RATE},
        return_timestamps=True,
        return_language=True,
        generate_kwargs=generate_kwargs,
    )
    heard = sorted({chunk["language"] for chunk in output["chunks"] if chunk.get("language")})
    return TextResult(
        MODEL_ID,
        str(translator.device),
        time.perf_counter() - started,
        output["text"].strip(),
        f"Source language: {', '.join(heard) or source_language} -> English",
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Translate speech into English.",
        "audio",
        source_language=DEFAULT_SOURCE_LANGUAGE,
    )
