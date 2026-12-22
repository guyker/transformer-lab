from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app import gradio_app
from core.cli import run_cli
from core.result import AnalysisResult, Prediction, SegmentResult
from examples import genre_pipeline, genre_step_by_step


class FakeInputs(dict):
    def to(self, device):
        return self


class FakeExtractor:
    sampling_rate = 1

    def __init__(self):
        self.batches = []

    def __call__(self, audio, *, sampling_rate, return_tensors):
        self.batches.append(len(audio))
        return FakeInputs(input_values=torch.tensor(np.stack(audio)))


class FakeModel:
    config = SimpleNamespace(num_labels=2, id2label={0: "rock", 1: "jazz"})

    def __call__(self, *, input_values):
        means = input_values.mean(dim=-1)
        return SimpleNamespace(logits=torch.stack((means, -means), dim=-1))


class FakePipeline:
    feature_extractor = SimpleNamespace(sampling_rate=1)
    model = FakeModel()
    device = "cpu"

    def __init__(self):
        self.batches = []

    def __call__(self, audio, *, top_k, batch_size):
        self.batches.append((len(audio), batch_size))
        inputs = torch.tensor(np.stack([item["raw"] for item in audio]))
        probabilities = self.model(input_values=inputs).logits.softmax(dim=-1)
        return [
            [{"label": self.model.config.id2label[i], "score": float(p)} for i, p in enumerate(row)]
            for row in probabilities
        ]


def test_both_examples_batch_report_progress_and_agree(monkeypatch, capsys):
    waveform = np.linspace(-1, 1, 95, dtype=np.float32)
    pipeline = FakePipeline()
    extractor = FakeExtractor()
    monkeypatch.setattr(genre_pipeline, "get_classifier", lambda: pipeline)
    monkeypatch.setattr(genre_step_by_step, "load_model", lambda: (extractor, FakeModel(), "cpu"))
    monkeypatch.setattr(genre_pipeline, "load_audio", lambda *_: waveform)
    monkeypatch.setattr(genre_step_by_step, "load_audio", lambda *_: waveform)
    pipeline_progress, manual_progress = [], []

    pipeline_result = genre_pipeline.analyze(
        "audio.wav",
        overlap_seconds=5,
        progress=lambda *args: pipeline_progress.append(args),
        verbose=True,
    )
    manual_result = genre_step_by_step.analyze(
        "audio.wav", overlap_seconds=5, progress=lambda *args: manual_progress.append(args)
    )

    assert pipeline.batches == [(2, 2), (1, 2), (1, 2)]
    assert extractor.batches == [2, 1, 1]
    assert pipeline_progress == manual_progress == [(2, 4), (3, 4), (4, 4)]
    assert [(s.start, s.end) for s in pipeline_result.segments] == [
        (0, 30),
        (25, 55),
        (50, 80),
        (75, 95),
    ]
    assert pipeline_result.top.label == manual_result.top.label
    assert pipeline_result.top.score == pytest.approx(manual_result.top.score)
    assert "waveform" in capsys.readouterr().out


def test_cli_passes_overlap_to_analyzer(capsys):
    calls = []

    def analyze(path, *, top_k, overlap_seconds):
        calls.append((path, top_k, overlap_seconds))
        return SimpleNamespace(to_text=lambda: "result")

    assert run_cli(analyze, "test", ["audio.wav", "--top-k", "3", "--overlap-seconds", "5"]) == 0
    assert calls == [("audio.wav", 3, 5)]
    assert "result" in capsys.readouterr().out


def test_ui_forwards_overlap_and_reports_batch_progress(monkeypatch):
    prediction = Prediction("rock", 0.8)
    result = AnalysisResult(
        "genre", "model", "cpu", 30, 1, [prediction], [SegmentResult(0, 30, [prediction])]
    )
    calls, updates = [], []

    def analyze(path, *, top_k, overlap_seconds, progress):
        calls.append((path, top_k, overlap_seconds))
        progress(1, 2)
        progress(2, 2)
        return result

    monkeypatch.setattr(gradio_app, "get_analyzer", lambda _: SimpleNamespace(analyze=analyze))
    scores, rows, info = gradio_app.run(
        "audio.wav", "test", 3, 5, progress=lambda value, **kw: updates.append((value, kw["desc"]))
    )

    assert calls == [("audio.wav", 3, 5)]
    assert [value for value, _ in updates] == [0, (1, 2), (2, 2)]
    assert scores == {"rock": 0.8}
    assert rows[0][2] == "rock"
    assert "rock" in info


def test_analyze_displays_progress_on_only_one_output():
    ui = gradio_app.build_ui()
    analyze = next(event for event in ui.config["dependencies"] if event["api_name"] == "run")
    overall = next(
        component
        for component in ui.config["components"]
        if component["props"].get("label") == "Overall"
    )

    assert analyze["show_progress_on"] == [overall["id"]]
