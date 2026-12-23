"""Smoke tests that download the real model. Run with: ``uv run pytest -m slow``."""

from __future__ import annotations

import pytest
import torch

from app.gradio_app import render
from app.registry import get_analyzer
from core.audio import chunk_audio, load_audio
from examples.audio import CHUNK_SECONDS, GENRE_MODEL_ID
from examples.audio.genre_step_by_step import load_model
from examples.text.sentiment import analyze as analyze_sentiment

GENRE_ANALYZERS = [get_analyzer("genre-pipeline"), get_analyzer("genre-step-by-step")]
GTZAN_GENRES = {
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock",
}  # fmt: skip

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("extension", [".wav", ".flac", ".mp3"])
def test_examples_agree_on_every_format(make_audio_file, extension):
    path = make_audio_file(extension, seconds=65.0)  # -> 3 segments
    results = [analyzer.analyze(str(path), top_k=10) for analyzer in GENRE_ANALYZERS]

    for result in results:
        assert result.model_id == GENRE_MODEL_ID
        assert result.device in {"cpu", "cuda", "cuda:0"}
        assert len(result.segments) == 3
        assert {p.label for p in result.overall} == GTZAN_GENRES
        assert sum(p.score for p in result.overall) == pytest.approx(1.0, abs=1e-3)

    pipeline_result, manual_result = results
    assert pipeline_result.top.label == manual_result.top.label
    assert pipeline_result.top.score == pytest.approx(manual_result.top.score, abs=1e-3)


def test_ui_renders_a_real_result(make_audio_file):
    result = GENRE_ANALYZERS[0].analyze(str(make_audio_file(".wav", seconds=5.0)), top_k=3)
    scores, rows, info = render(result)
    assert len(scores) == 3
    assert len(rows) == 1
    assert result.top.label in info


def test_text_sentiment_handles_input_longer_than_the_token_limit():
    result = analyze_sentiment("I absolutely loved this film. " * 120, max_length=32)

    assert result.top.label == "POSITIVE"
    assert {prediction.label for prediction in result.overall} == {"POSITIVE", "NEGATIVE"}
    assert sum(prediction.score for prediction in result.overall) == pytest.approx(1.0, abs=1e-3)


def test_examples_agree_with_overlap_and_report_progress(make_audio_file):
    path = make_audio_file(".wav", seconds=65.0)
    progress = [[], []]
    results = []
    for analyzer, updates in zip(GENRE_ANALYZERS, progress, strict=True):
        results.append(
            analyzer.analyze(
                str(path),
                top_k=10,
                overlap_seconds=5,
                progress=lambda completed, total, target=updates: target.append((completed, total)),
            )
        )

    assert progress == [[(2, 3), (3, 3)], [(2, 3), (3, 3)]]
    assert [(s.start, s.end) for s in results[0].segments] == [(0, 30), (25, 55), (50, 65)]
    assert {p.label: p.score for p in results[0].overall} == pytest.approx(
        {p.label: p.score for p in results[1].overall}, abs=1e-3
    )

    extractor, model, device = load_model()
    waveform = load_audio(path, extractor.sampling_rate)
    chunks = chunk_audio(waveform, extractor.sampling_rate, CHUNK_SECONDS, overlap_seconds=5)
    for chunk, segment in zip(chunks, results[1].segments, strict=True):
        inputs = extractor(chunk.audio, sampling_rate=extractor.sampling_rate, return_tensors="pt")
        with torch.inference_mode():
            probabilities = model(**inputs.to(device)).logits.softmax(dim=-1)[0].cpu()
        single = {model.config.id2label[i]: float(p) for i, p in enumerate(probabilities)}
        assert {p.label: p.score for p in segment.predictions} == pytest.approx(single, abs=1e-3)
