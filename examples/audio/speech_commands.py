"""Recognize one short spoken command with Wav2Vec2.

Try a clip saying "yes", "stop", or "go". This predicts a fixed vocabulary,
not a transcript. Run: uv run python -m examples.audio.speech_commands command.wav --top-k 3
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import pipeline

from core.audio import load_audio
from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "superb/wav2vec2-base-superb-ks"

DEFAULT_TOP_K = 3
MAX_TOP_K = 12


@lru_cache(maxsize=1)
def get_classifier():
    return pipeline("audio-classification", model=MODEL_ID, device=pick_device())


def analyze(
    audio_path: str,
    top_k: int = DEFAULT_TOP_K,
) -> ClassificationResult:
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Choose between 1 and {MAX_TOP_K} command labels.")
    started = time.perf_counter()
    # Speech Commands training clips are about one second; allow a little recording margin.
    sampling_rate = 16_000
    waveform = load_audio(audio_path, sampling_rate)
    if len(waveform) > 3 * sampling_rate:
        raise ValueError("Use a clip of at most 3 seconds containing one command.")

    classifier = get_classifier()
    # A waveform plus its sample rate lets the pipeline extract features without decoding again.
    scores = classifier({"raw": waveform, "sampling_rate": sampling_rate}, top_k=top_k)
    return ClassificationResult(
        "speech command",
        MODEL_ID,
        str(classifier.device),
        time.perf_counter() - started,
        [Prediction(item["label"], item["score"]) for item in scores],
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Recognize a spoken command.", "audio", top_k=DEFAULT_TOP_K)
