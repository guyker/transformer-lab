"""Example B: music genre step by step.

Uses ``AutoFeatureExtractor`` + ``AutoModelForAudioClassification`` directly.

This does exactly what ``pipeline("audio-classification")`` does in example A, but every
step is written out so you can see the tensors move:

    file --load/resample--> waveform (samples,)          float32, 16 kHz, mono
         --chunk-->         chunk    (<= 30 s * 16000,)
         --feature extractor--> input_values (batch, samples) normalized per waveform
         --model-->         logits   (batch, 10)           one raw score per genre
         --softmax-->       probabilities (batch, 10)      each row sums to 1
         --id2label-->      {"rock": 0.83, ...}

The model is DistilHuBERT fine-tuned on GTZAN (10 genres, 30-second clips). Inside, a CNN
turns the waveform into ~50 frames per second, a 2-layer transformer encoder contextualizes
them, the frames are mean-pooled and a linear layer maps them to 10 genre logits.
See ``examples/genre_pipeline.py`` for model background and limitations.

Run it:  ``uv run python -m examples.audio.genre_step_by_step path/to/song.flac``
(the CLI prints the tensor shapes of every step).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import lru_cache, partial

import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from core.audio import chunk_audio, chunk_batches, load_audio
from core.cli import run_cli
from core.device import pick_device
from core.result import AnalysisResult, build_result
from examples.audio import BATCH_SIZE, CHUNK_SECONDS, GENRE_MODEL_ID, MAX_AUDIO_BATCH_SIZE


@lru_cache(maxsize=1)
def load_model():
    """Step 0: download (first time only) and load the feature extractor and the model."""
    device = pick_device()
    feature_extractor = AutoFeatureExtractor.from_pretrained(GENRE_MODEL_ID)
    model = AutoModelForAudioClassification.from_pretrained(GENRE_MODEL_ID)
    model.to(device).eval()  # eval(): turn off dropout, we are not training
    return feature_extractor, model, device


def analyze(
    audio_path: str,
    top_k: int = 5,
    verbose: bool = False,
    *,
    overlap_seconds: float = 0.0,
    batch_size: int = BATCH_SIZE,
    progress: Callable[[int, int], None] | None = None,
) -> AnalysisResult:
    if not 1 <= batch_size <= MAX_AUDIO_BATCH_SIZE:
        raise ValueError(f"Audio batch size must be between 1 and {MAX_AUDIO_BATCH_SIZE}.")
    started = time.perf_counter()
    feature_extractor, model, device = load_model()
    show = print if verbose else (lambda *args: None)

    # Step 1: load the audio as a mono waveform at the rate the model was trained on.
    sampling_rate = feature_extractor.sampling_rate  # 16_000
    waveform = load_audio(audio_path, sampling_rate)
    show(f"step 1  waveform        {waveform.shape} @ {sampling_rate} Hz")

    # Step 2: split into ~30 s chunks (the training clip length).
    chunks = chunk_audio(waveform, sampling_rate, CHUNK_SECONDS, overlap_seconds=overlap_seconds)
    show(f"step 2  chunks          {len(chunks)} x ~{CHUNK_SECONDS:.0f}s")

    segment_probabilities = []
    for batch in chunk_batches(chunks, batch_size):
        # Step 3: the feature extractor normalizes the waveform and returns PyTorch tensors.
        inputs = feature_extractor(
            [chunk.audio for chunk in batch], sampling_rate=sampling_rate, return_tensors="pt"
        )
        inputs = inputs.to(device)
        show(f"step 3  input_values    {tuple(inputs['input_values'].shape)}")

        # Step 4: forward pass. inference_mode() skips gradient bookkeeping (faster, less memory).
        with torch.inference_mode():
            logits = model(**inputs).logits
        show(f"step 4  logits          {tuple(logits.shape)}")

        # Step 5: softmax turns logits into probabilities; id2label maps index -> genre name.
        probabilities = logits.softmax(dim=-1).cpu()
        show(f"step 5  probabilities   {tuple(probabilities.shape)}")
        segment_probabilities.extend(
            {model.config.id2label[i]: float(p) for i, p in enumerate(row)} for row in probabilities
        )
        if progress is not None:
            progress(len(segment_probabilities), len(chunks))

    # Step 6: average the chunk probabilities into an overall answer and keep the top-k.
    return build_result(
        characteristic="genre",
        model_id=GENRE_MODEL_ID,
        device=device,
        chunks=chunks,
        segment_probabilities=segment_probabilities,
        top_k_count=top_k,
        elapsed_seconds=time.perf_counter() - started,
    )


if __name__ == "__main__":
    raise SystemExit(
        run_cli(partial(analyze, verbose=True), "Music genre via feature extractor + model")
    )
