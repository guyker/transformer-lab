"""Example A: music genre with ``transformers.pipeline`` -- the shortest path.

What happens
------------
``pipeline("audio-classification", model=...)`` bundles three things for you:
the *feature extractor* (turns raw audio into model inputs), the *model* (a DistilHuBERT
transformer fine-tuned to classify music) and the *post-processing* (softmax + labels).
You hand it a 16 kHz waveform and get back ``[{"label": "rock", "score": 0.83}, ...]``.

The model
---------
``sanchit-gandhi/distilhubert-finetuned-gtzan`` (~24M parameters) is DistilHuBERT, a
distilled self-supervised speech transformer, fine-tuned on GTZAN: 1,000 30-second clips in
10 genres (blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock).
It is a teaching model: GTZAN is small and dated, so expect rough results on modern music
and on anything outside those 10 genres.

Long files
----------
The model was trained on 30-second clips, so we split the song into ~30 s chunks, classify
each one and average the probabilities (weighted by chunk length) for the overall answer.

Run it:  ``uv run python -m examples.audio.genre_pipeline path/to/song.mp3``
"""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import lru_cache, partial

from transformers import pipeline

from core.audio import chunk_audio, chunk_batches, load_audio
from core.cli import run_cli
from core.device import pick_device
from core.result import AnalysisResult, build_result
from examples.audio import BATCH_SIZE, CHUNK_SECONDS, GENRE_MODEL_ID, MAX_AUDIO_BATCH_SIZE


@lru_cache(maxsize=1)
def get_classifier():
    """Load the pipeline once (downloads ~95 MB to the Hugging Face cache on first use)."""
    return pipeline("audio-classification", model=GENRE_MODEL_ID, device=pick_device())


def analyze(
    audio_path: str,
    top_k: int = 5,
    *,
    overlap_seconds: float = 0.0,
    batch_size: int = BATCH_SIZE,
    progress: Callable[[int, int], None] | None = None,
    verbose: bool = False,
) -> AnalysisResult:
    if not 1 <= batch_size <= MAX_AUDIO_BATCH_SIZE:
        raise ValueError(f"Audio batch size must be between 1 and {MAX_AUDIO_BATCH_SIZE}.")
    started = time.perf_counter()
    classifier = get_classifier()

    # Step 1: decode the file to the mono sample rate the model expects (16 kHz).
    sampling_rate = classifier.feature_extractor.sampling_rate
    audio = load_audio(audio_path, sampling_rate)
    if verbose:
        print(f"step 1  waveform        {audio.shape} @ {sampling_rate} Hz")

    # Step 2: cut it into ~30 s chunks.
    chunks = chunk_audio(audio, sampling_rate, CHUNK_SECONDS, overlap_seconds=overlap_seconds)
    if verbose:
        print(f"step 2  chunks          {len(chunks)}; first shape {chunks[0].audio.shape}")

    # Step 3: classify every chunk. Asking for all labels (top_k = number of classes) gives
    # us full probability distributions, which we need to average across chunks.
    segment_probabilities = []
    for batch in chunk_batches(chunks, batch_size):
        outputs = classifier(
            [{"raw": chunk.audio, "sampling_rate": sampling_rate} for chunk in batch],
            top_k=classifier.model.config.num_labels,
            batch_size=batch_size,
        )
        segment_probabilities.extend({o["label"]: o["score"] for o in output} for output in outputs)
        if verbose:
            print(f"step 3  scores         ({len(outputs)}, {classifier.model.config.num_labels})")
        if progress is not None:
            progress(len(segment_probabilities), len(chunks))

    # Step 4: average over chunks and keep the top-k labels.
    return build_result(
        characteristic="genre",
        model_id=GENRE_MODEL_ID,
        device=str(classifier.device),
        chunks=chunks,
        segment_probabilities=segment_probabilities,
        top_k_count=top_k,
        elapsed_seconds=time.perf_counter() - started,
    )


if __name__ == "__main__":
    raise SystemExit(
        run_cli(partial(analyze, verbose=True), "Music genre via transformers.pipeline")
    )
