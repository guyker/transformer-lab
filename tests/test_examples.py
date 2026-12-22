"""Smoke tests that download the real model. Run with: ``uv run pytest -m slow``."""

from __future__ import annotations

import pytest

from app.gradio_app import render
from app.registry import ANALYZERS
from examples import GENRE_MODEL_ID

GTZAN_GENRES = {
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock",
}  # fmt: skip

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("extension", [".wav", ".flac", ".mp3"])
def test_examples_agree_on_every_format(make_audio_file, extension):
    path = make_audio_file(extension, seconds=65.0)  # -> 3 segments
    results = [analyzer.analyze(str(path), top_k=10) for analyzer in ANALYZERS]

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
    result = ANALYZERS[0].analyze(str(make_audio_file(".wav", seconds=5.0)), top_k=3)
    scores, rows, info = render(result)
    assert len(scores) == 3
    assert len(rows) == 1
    assert result.top.label in info
