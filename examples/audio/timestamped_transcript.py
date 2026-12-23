"""Transcribe English speech into a table of timestamped lines with Whisper Tiny.en.

Run: uv run python -m examples.audio.timestamped_transcript speech.flac
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import pipeline

from core.audio import load_audio
from core.cli import run_single_cli
from core.device import pick_device
from core.result import TableResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "openai/whisper-tiny.en"

SAMPLING_RATE = 16_000
# Longer audio is transcribed one 30-second window at a time; ten minutes keeps the UI responsive.
MAX_SECONDS = 600


@lru_cache(maxsize=1)
def get_transcriber():
    return pipeline("automatic-speech-recognition", model=MODEL_ID, device=pick_device())


def analyze(audio_path: str) -> TableResult:
    started = time.perf_counter()
    waveform = load_audio(audio_path, SAMPLING_RATE)
    duration = len(waveform) / SAMPLING_RATE
    if duration > MAX_SECONDS:
        raise ValueError(f"Use a recording of at most {MAX_SECONDS // 60} minutes.")

    transcriber = get_transcriber()
    # Whisper's vocabulary contains 1,501 timestamp tokens, <|0.00|> to <|30.00|> in 0.02 s
    # steps. With return_timestamps=True the decoder writes one before and after each phrase,
    # e.g. "<|0.00|> Hello there.<|1.40|>", and the pipeline turns those pairs into
    # (start, end) seconds. They also let Whisper continue across 30-second windows.
    output = transcriber(
        {"raw": waveform, "sampling_rate": SAMPLING_RATE},
        return_timestamps=True,
    )
    rows = []
    for chunk in output["chunks"]:
        text = chunk["text"].strip()
        # Long-form decoding of a tiny model occasionally yields an empty segment; skip it.
        if not text:
            continue
        start, end = chunk["timestamp"]
        start = start or 0.0
        # The last phrase can lack a closing timestamp when the audio ends mid-sentence.
        end = duration if end is None else max(end, start)
        rows.append([round(start, 2), round(end, 2), text])
    return TableResult(
        MODEL_ID,
        str(transcriber.device),
        time.perf_counter() - started,
        ["start (s)", "end (s)", "text"],
        rows,
        f"{len(rows)} line(s) from {duration:.1f} s of audio",
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Transcribe English speech with timestamps.", "audio")
