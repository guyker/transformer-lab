"""The analyzers the UI offers. To add an example to the UI, add one ``Analyzer`` line here."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from core.result import AnalysisResult
from examples import genre_pipeline, genre_step_by_step


@dataclass(frozen=True)
class Analyzer:
    name: str
    description: str
    analyze: Callable[..., AnalysisResult]  # also accepts overlap_seconds and progress


ANALYZERS: list[Analyzer] = [
    Analyzer(
        "Genre - pipeline (A)",
        "examples/genre_pipeline.py: transformers.pipeline('audio-classification')",
        genre_pipeline.analyze,
    ),
    Analyzer(
        "Genre - step by step (B)",
        "examples/genre_step_by_step.py: AutoFeatureExtractor + AutoModelForAudioClassification",
        genre_step_by_step.analyze,
    ),
]


def get_analyzer(name: str) -> Analyzer:
    for analyzer in ANALYZERS:
        if analyzer.name == name:
            return analyzer
    raise KeyError(f"Unknown analyzer: {name}")
