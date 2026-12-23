from __future__ import annotations

from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import gradio as gr
import numpy as np
import pytest
import torch
from PIL import Image

from app import gradio_app
from app.registry import catalog_choices, get_analyzer
from core.cli import run_cli
from core.result import AnalysisResult, Prediction, SegmentResult
from examples.audio import genre_pipeline, genre_step_by_step, speech_commands, speech_transcription
from examples.image import resnet as image_resnet
from examples.image import vit as image_vit
from examples.text import sentiment as text_sentiment
from examples.text import topic as text_topic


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
        batch_size=3,
        verbose=True,
    )
    manual_result = genre_step_by_step.analyze(
        "audio.wav",
        overlap_seconds=5,
        progress=lambda *args: manual_progress.append(args),
        batch_size=3,
    )

    assert pipeline.batches == [(3, 3), (1, 3)]
    assert extractor.batches == [3, 1]
    assert pipeline_progress == manual_progress == [(3, 4), (4, 4)]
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


def test_ui_forwards_overlap_and_reports_batch_progress():
    prediction = Prediction("rock", 0.8)
    result = AnalysisResult(
        "genre", "model", "cpu", 30, 1, [prediction], [SegmentResult(0, 30, [prediction])]
    )
    calls, updates = [], []

    def analyze(path, *, top_k, overlap_seconds, batch_size, progress):
        calls.append((path, top_k, overlap_seconds, batch_size))
        progress(1, 2)
        progress(2, 2)
        return result

    analyzer = replace(get_analyzer("genre-pipeline"), analyze=analyze)
    scores, rows, info, arguments, _ = gradio_app.run(
        analyzer,
        ["audio.wav"],
        [3, 5, 1],
        progress=lambda value, **kw: updates.append((value, kw["desc"])),
    )

    assert calls == [("audio.wav", 3, 5, 1)]
    assert [value for value, _ in updates] == [0, (1, 2), (2, 2)]
    assert scores == {"rock": 0.8}
    assert rows[0][2] == "rock"
    assert "rock" in info
    assert arguments == {"top_k": 3, "overlap_seconds": 5, "batch_size": 1}


def test_analyze_displays_progress_on_only_one_output():
    with gr.Blocks() as ui:
        gradio_app.build_experiment(get_analyzer("genre-pipeline"))
    analyze = next(
        event for event in ui.config["dependencies"] if event["api_name"] == "run_selected"
    )
    overall = next(
        component
        for component in ui.config["components"]
        if component["props"].get("label") == "Overall genre"
    )

    assert analyze["show_progress_on"] == [overall["id"]]


def test_run_clears_previous_output_before_inference_and_counts_runs():
    with gr.Blocks() as ui:
        gradio_app.build_experiment(get_analyzer("text-sentiment"))
    events = ui.config["dependencies"]
    start = next(event for event in events if event["api_name"] == "start_run")
    analyze = next(event for event in events if event["api_name"] == "run_selected")
    overall = next(
        c["id"] for c in ui.config["components"] if c["props"].get("label") == "Sentiment"
    )

    assert start["queue"] is False and overall in start["outputs"]
    assert analyze["trigger_after"] == start["id"]
    cleared_scores, cleared_rows, message, count = gradio_app.start_run(1)
    assert (cleared_scores, cleared_rows, count) == (None, None, 2)
    assert message.startswith("Run 2 started")


def test_long_run_warns_then_displays_result(monkeypatch):
    started, release = Event(), Event()
    updates = []

    def slow_run(analyzer, sources, values, progress):
        progress(0, desc="Loading model")
        started.set()
        assert release.wait(5)
        return {"positive": 0.9}, [], "Finished", {"top_k": 1}, "result"

    monkeypatch.setattr(gradio_app, "run", slow_run)
    monkeypatch.setattr(gradio_app, "WAIT_WARNING_SECONDS", 0.01)
    results = gradio_app.run_with_feedback(
        get_analyzer("text-sentiment"),
        ["Hello"],
        [1, 64],
        3,
        lambda value, **kw: updates.append((value, kw["desc"])),
    )
    try:
        warning = next(results)
        assert started.is_set()
        assert "Run 3 is still working" in warning[2]
        assert "download a model" in warning[2]
        assert updates == [(0, "Loading model")]
    finally:
        release.set()
    assert next(results) == ({"positive": 0.9}, [], "Finished  \nrun 3", {"top_k": 1}, "result")
    with pytest.raises(StopIteration):
        next(results)


@pytest.mark.parametrize("unexpected", [False, True])
def test_run_errors_remain_visible(monkeypatch, caplog, unexpected):
    def fail(*args):
        if unexpected:
            raise RuntimeError("internal detail")
        raise gr.Error("Cannot load model.")

    monkeypatch.setattr(gradio_app, "run", fail)
    result = list(
        gradio_app.run_with_feedback(
            get_analyzer("text-sentiment"), ["Hello"], [1, 64], 2, gr.Progress()
        )
    )
    assert len(result) == 1
    assert "**Run 2 failed:**" in result[0][2]
    if unexpected:
        assert "Check the app terminal" in result[0][2]
        assert "internal detail" in caplog.text
    else:
        assert "Cannot load model." in result[0][2]


def test_text_workbench_uses_text_settings_and_actual_source(monkeypatch):
    analyzer = get_analyzer("text-sentiment")
    calls = []

    def classify(text, **kwargs):
        calls.append((text, kwargs))
        return [{"label": "NEGATIVE", "score": 0.1}, {"label": "POSITIVE", "score": 0.9}]

    classify.device = "cpu"
    monkeypatch.setattr(text_sentiment, "get_classifier", lambda: classify)
    assert analyzer.id in dict(catalog_choices("Text")).values()
    filename, source = analyzer.source()
    assert filename == "examples/text/sentiment.py"
    assert 'pipeline("text-classification"' in source

    scores, rows, info, arguments, *_ = gradio_app.run(analyzer, ["Great!"], [1, 64], gr.Progress())
    assert calls == [("Great!", {"truncation": True, "max_length": 64, "top_k": None})]
    assert scores == {"POSITIVE": 0.9}
    assert rows == []
    assert "sentiment" in info and "segment" not in info
    assert arguments == {"top_k": 1, "max_length": 64}

    with pytest.raises(gr.Error, match="whole number"):
        gradio_app.run(analyzer, ["Great!"], [1, 64.5], gr.Progress())


def test_repeated_text_runs_identify_the_input_that_produced_each_result(monkeypatch):
    analyzer = get_analyzer("text-topic")

    def classify(text, **_):
        label = "sports" if "team" in text else "politics"
        return {"labels": [label, "business"], "scores": [0.9, 0.1]}

    classify.device = "cpu"
    monkeypatch.setattr(text_topic, "get_classifier", lambda: classify)
    first = gradio_app.run(analyzer, ["The team won."], [1], gr.Progress())
    second = gradio_app.run(analyzer, ["Parliament   voted."], [1], gr.Progress())

    assert first[0] == {"sports": 0.9} and "“The team won.”" in first[2]
    assert second[0] == {"politics": 0.9} and "“Parliament voted.”" in second[2]
    assert "finished at" in second[2]


def test_audio_transcription_workbench_returns_text_instead_of_labels(monkeypatch):
    analyzer = get_analyzer("speech-transcription")

    def transcribe(audio, *, generate_kwargs):
        assert audio["sampling_rate"] == 16_000
        assert len(audio["raw"]) == 16_000
        assert generate_kwargs == {"max_new_tokens": 64}
        return {"text": "  A short transcript.  "}

    transcribe.device = "cpu"
    monkeypatch.setattr(speech_transcription, "load_audio", lambda *_: np.zeros(16_000))
    monkeypatch.setattr(speech_transcription, "get_transcriber", lambda: transcribe)
    text, rows, info, arguments, *_ = gradio_app.run(analyzer, ["speech.wav"], [64], gr.Progress())

    assert text == "A short transcript."
    assert rows == []
    assert "Done." in info
    assert arguments == {"max_new_tokens": 64}


@pytest.mark.parametrize(("module", "length"), [(speech_transcription, 30), (speech_commands, 3)])
def test_short_speech_examples_reject_long_audio(monkeypatch, module, length):
    monkeypatch.setattr(module, "load_audio", lambda *_: np.zeros(length * 16_000 + 1))
    with pytest.raises(ValueError, match=f"at most {length} seconds"):
        module.analyze("too-long.wav")


def test_image_workbench_converts_upload_to_rgb_and_hides_audio_segments(monkeypatch, tmp_path):
    analyzer = get_analyzer("image-vit")
    path = tmp_path / "gray.png"
    Image.new("L", (8, 8), 128).save(path)

    def classify(image, *, top_k):
        assert image.mode == "RGB" and image.getpixel((0, 0)) == (128, 128, 128)
        assert top_k == 1
        return [{"label": "cat", "score": 0.9}]

    classify.device = "cpu"
    monkeypatch.setattr(image_vit, "get_classifier", lambda: classify)
    scores, rows, _, _, *_ = gradio_app.run(analyzer, [str(path)], [1], gr.Progress())
    with gr.Blocks() as ui:
        gradio_app.build_experiment(analyzer)

    components = ui.config["components"]
    image = next(c["props"] for c in components if c["type"] == "image")
    segments = next(c["props"] for c in components if c["props"].get("label") == "Per segment")
    assert image["type"] == "filepath"
    assert segments["visible"] is False
    assert scores == {"cat": 0.9}
    assert rows == []


def test_resnet_scores_are_normalized_before_display_selection(monkeypatch, tmp_path):
    path = tmp_path / "rgb.png"
    Image.new("RGB", (8, 8)).save(path)

    def process(*, images, return_tensors):
        assert images.mode == "RGB" and return_tensors == "pt"
        return FakeInputs(pixel_values=torch.zeros(1, 3, 8, 8))

    def model(*, pixel_values):
        assert pixel_values.shape == (1, 3, 8, 8)
        return SimpleNamespace(logits=torch.tensor([[0.0, 2.0, 1.0]]))

    model.config = SimpleNamespace(id2label={0: "a", 1: "b", 2: "c"})
    monkeypatch.setattr(image_resnet, "load_model", lambda: (process, model, "cpu"))
    result = image_resnet.analyze(str(path), top_k=1)
    assert len(result.overall) == 1
    assert result.top.label == "b"
    assert result.top.score == pytest.approx(0.66524, abs=1e-5)


def test_zero_shot_topics_compete_before_display_selection(monkeypatch):
    def classify(text, *, candidate_labels, hypothesis_template, multi_label):
        assert text == "The team won."
        assert "sports" in candidate_labels and len(candidate_labels) > 1
        assert hypothesis_template.format("sports").endswith("sports.")
        assert multi_label is False
        return {"labels": ["sports", "business"], "scores": [0.8, 0.2]}

    classify.device = "cpu"
    monkeypatch.setattr(text_topic, "get_classifier", lambda: classify)
    result = text_topic.analyze("The team won.", top_k=1)
    assert result.overall == [Prediction("sports", 0.8)]
