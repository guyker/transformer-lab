"""Match a recording against any sound labels you type, with CLAP audio-text embeddings.

Run: uv run python -m examples.audio.zero_shot clip.wav --labels "dog barking, music, speech"
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import ClapModel, ClapProcessor

from core.audio import chunk_audio, load_audio
from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, aggregate, top_k

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "laion/clap-htsat-unfused"

# CLAP's feature extractor expects 48 kHz audio, three times the usual speech rate.
SAMPLING_RATE = 48_000
# The audio encoder reads 10-second clips; longer audio is scored in 10-second windows.
WINDOW_SECONDS = 10.0
MIN_WINDOW_SECONDS = 1.0
# Only the first minute is analyzed to keep the response time short.
MAX_SECONDS = 60
MAX_LABELS = 20
DEFAULT_LABELS = "dog barking, music, speech, rain, car engine, applause"
# CLAP was trained on captions, so a sentence describes a label better than a bare word.
PROMPT = "This is a sound of {}."


@lru_cache(maxsize=1)
def get_model():
    processor = ClapProcessor.from_pretrained(MODEL_ID)
    model = ClapModel.from_pretrained(MODEL_ID).to(pick_device()).eval()
    return processor, model


def parse_labels(labels: str) -> list[str]:
    """Split comma-separated labels, dropping blanks and duplicates."""
    parsed = list(dict.fromkeys(label.strip() for label in labels.split(",") if label.strip()))
    if len(parsed) < 2:
        raise ValueError("Enter at least two comma-separated labels.")
    if len(parsed) > MAX_LABELS:
        raise ValueError(f"Enter at most {MAX_LABELS} labels.")
    return parsed


def analyze(
    audio_path: str,
    labels: str = DEFAULT_LABELS,
) -> ClassificationResult:
    candidates = parse_labels(labels)
    started = time.perf_counter()
    waveform = load_audio(audio_path, SAMPLING_RATE)[: MAX_SECONDS * SAMPLING_RATE]
    windows = chunk_audio(waveform, SAMPLING_RATE, WINDOW_SECONDS, min_last_seconds=0)
    windows = [w for w in windows if w.end - w.start >= MIN_WINDOW_SECONDS] or windows[:1]

    processor, model = get_model()
    prompts = [PROMPT.format(label) for label in candidates]
    window_probabilities = []
    for window in windows:
        # One call prepares both modalities: a log-Mel spectrogram for the audio encoder
        # (HTSAT, a Swin-style audio transformer) and token ids for the text encoder (RoBERTa).
        inputs = processor(
            text=prompts,
            audio=[window.audio],
            sampling_rate=SAMPLING_RATE,
            return_tensors="pt",
            padding=True,
        ).to(model.device)
        with torch.no_grad():
            output = model(**inputs)
        # Contrastive training pulled matching audio and caption embeddings together in one
        # shared space. logits_per_audio is their cosine similarity times a learned scale;
        # softmax over YOUR labels turns it into "which of these descriptions fits best".
        probabilities = torch.softmax(output.logits_per_audio[0], dim=-1).cpu().tolist()
        window_probabilities.append(dict(zip(candidates, probabilities, strict=True)))

    # Score every label in every window, then average weighted by window length.
    overall = aggregate(windows, window_probabilities)
    return ClassificationResult(
        "sound (zero-shot)",
        MODEL_ID,
        str(model.device),
        time.perf_counter() - started,
        top_k(overall, len(candidates)),
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Zero-shot sound classification.", "audio", labels=DEFAULT_LABELS)
