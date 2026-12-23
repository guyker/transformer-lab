"""Recognise the emotion in a spoken utterance: neutral, happy, angry or sad.

Run: uv run python -m examples.audio.speech_emotion utterance.wav --top-k 4
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from core.audio import load_audio
from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "superb/wav2vec2-base-superb-er"

SAMPLING_RATE = 16_000
# IEMOCAP utterances are a few seconds long; a long recording mixes many emotions into one score.
MAX_SECONDS = 30
DEFAULT_TOP_K = 4
MAX_TOP_K = 4
# The checkpoint's id2label uses IEMOCAP's short codes.
READABLE = {"neu": "neutral", "hap": "happy", "ang": "angry", "sad": "sad"}


@lru_cache(maxsize=1)
def get_model():
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = AutoModelForAudioClassification.from_pretrained(MODEL_ID).to(pick_device()).eval()
    return extractor, model


def analyze(
    audio_path: str,
    top_k: int = DEFAULT_TOP_K,
) -> ClassificationResult:
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Choose between 1 and {MAX_TOP_K} emotion labels.")
    started = time.perf_counter()
    waveform = load_audio(audio_path, SAMPLING_RATE)
    if len(waveform) > MAX_SECONDS * SAMPLING_RATE:
        raise ValueError(f"Use one utterance of at most {MAX_SECONDS} seconds.")
    if len(waveform) < SAMPLING_RATE // 10:
        raise ValueError("The clip is too short; use at least a tenth of a second of speech.")

    extractor, model = get_model()
    # Wav2Vec2 reads the raw waveform: the extractor only checks the sampling rate and
    # packs the samples into input_values (batch, samples).
    inputs = extractor(waveform, sampling_rate=SAMPLING_RATE, return_tensors="pt")
    with torch.no_grad():
        # A CNN turns the waveform into ~50 frames per second, the transformer layers add
        # context, and the head averages the frames into one vector -> 4 logits.
        logits = model(**inputs.to(model.device)).logits[0].cpu()
    # Exactly one emotion is assumed per utterance, so softmax makes the scores sum to 1.
    probabilities = torch.softmax(logits, dim=-1)
    ranked = sorted(enumerate(probabilities.tolist()), key=lambda item: item[1], reverse=True)
    labels = model.config.id2label
    return ClassificationResult(
        "speech emotion",
        MODEL_ID,
        str(model.device),
        time.perf_counter() - started,
        [Prediction(READABLE.get(labels[i], labels[i]), p) for i, p in ranked[:top_k]],
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Recognise the emotion in speech.", "audio", top_k=DEFAULT_TOP_K)
