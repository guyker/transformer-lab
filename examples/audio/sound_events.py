"""Tag the sounds in a recording (speech, music, dog, siren...) with the 527 AudioSet classes.

Run: uv run python -m examples.audio.sound_events clip.wav --top-k 5 --max-seconds 30
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import ASTForAudioClassification, AutoFeatureExtractor

from core.audio import chunk_audio, load_audio
from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult
from core.result import top_k as best_labels

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"

SAMPLING_RATE = 16_000
# AST was trained on 10-second AudioSet clips: its feature extractor pads or truncates every
# input to 1024 spectrogram frames (10.24 s), so longer audio is scored in 10-second windows.
WINDOW_SECONDS = 10.0
# Windows shorter than this at the end of a recording are mostly padding; they are skipped.
MIN_WINDOW_SECONDS = 1.0
DEFAULT_TOP_K = 5
MAX_TOP_K = 20
DEFAULT_MAX_SECONDS = 30
MAX_SECONDS = 120


@lru_cache(maxsize=1)
def get_model():
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = ASTForAudioClassification.from_pretrained(MODEL_ID).to(pick_device()).eval()
    return extractor, model


def analyze(
    audio_path: str,
    top_k: int = DEFAULT_TOP_K,
    *,
    max_seconds: int = DEFAULT_MAX_SECONDS,
) -> ClassificationResult:
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Choose between 1 and {MAX_TOP_K} sound labels.")
    if not 10 <= max_seconds <= MAX_SECONDS:
        raise ValueError(f"Seconds to analyze must be between 10 and {MAX_SECONDS}.")
    started = time.perf_counter()
    waveform = load_audio(audio_path, SAMPLING_RATE)
    total_seconds = len(waveform) / SAMPLING_RATE
    # Only the beginning is analyzed so a long file cannot tie up the model for minutes.
    waveform = waveform[: max_seconds * SAMPLING_RATE]

    windows = chunk_audio(waveform, SAMPLING_RATE, WINDOW_SECONDS, min_last_seconds=0)
    windows = [w for w in windows if w.end - w.start >= MIN_WINDOW_SECONDS] or windows[:1]

    extractor, model = get_model()
    device = model.device
    best = torch.zeros(model.config.num_labels)
    for window in windows:
        # The extractor turns the waveform into a 128-band log-Mel spectrogram (1024 frames),
        # which AST cuts into 16x16 patches, like a Vision Transformer reading an image.
        features = extractor(window.audio, sampling_rate=SAMPLING_RATE, return_tensors="pt")
        with torch.no_grad():
            logits = model(**features.to(device)).logits[0].cpu()
        # AudioSet is multi-label: a clip can contain speech AND music AND a dog at once.
        # Sigmoid scores each of the 527 classes independently in [0, 1]; softmax would force
        # the classes to compete and sum to 1, hiding every sound but the loudest one.
        probabilities = torch.sigmoid(logits)
        # A sound counts if it occurs in any window, so keep each class's highest score.
        best = torch.maximum(best, probabilities)

    labels = model.config.id2label
    scores = {labels[index]: float(score) for index, score in enumerate(best)}
    analyzed = min(total_seconds, max_seconds)
    return ClassificationResult(
        f"sound events (first {analyzed:.0f} s of {total_seconds:.0f} s)",
        MODEL_ID,
        str(device),
        time.perf_counter() - started,
        best_labels(scores, top_k),
    )


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Tag sound events with AudioSet labels.",
        "audio",
        top_k=DEFAULT_TOP_K,
        max_seconds=DEFAULT_MAX_SECONDS,
    )
