"""The workbench catalog: runnable examples and their editable settings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from inspect import getmodule, getsource
from typing import Literal

from core.audio import MIN_OVERLAP_HOP_SECONDS
from core.result import AnalysisResult, ClassificationResult
from examples import (
    BATCH_SIZE,
    CHUNK_SECONDS,
    MAX_AUDIO_BATCH_SIZE,
    genre_pipeline,
    genre_step_by_step,
    text_sentiment,
)


@dataclass(frozen=True)
class Setting:
    argument: str
    label: str
    default: int | float
    minimum: int | float
    maximum: int | float
    help: str

    def parse(self, value: float | None) -> int | float:
        if value is None or not self.minimum <= value <= self.maximum:
            raise ValueError(f"{self.label} must be between {self.minimum} and {self.maximum}.")
        if isinstance(self.default, int):
            if value != int(value):
                raise ValueError(f"{self.label} must be a whole number.")
            return int(value)
        return value


@dataclass(frozen=True)
class Analyzer:
    id: str
    group: Literal["Audio", "Text"]
    name: str
    description: str
    analyze: Callable[..., AnalysisResult | ClassificationResult]
    settings: tuple[Setting, ...]

    def source(self) -> tuple[str, str]:
        module = getmodule(self.analyze)
        if module is None:
            raise OSError(f"Cannot locate the source for {self.name}.")
        return f"{module.__name__.replace('.', '/')}.py", getsource(module)


AUDIO_SETTINGS = (
    Setting("top_k", "Top-k labels", 5, 1, 10, "How many genre scores to show."),
    Setting(
        "overlap_seconds",
        "Chunk overlap (seconds)",
        0.0,
        0,
        CHUNK_SECONDS - MIN_OVERLAP_HOP_SECONDS,
        "Audio repeated at each chunk boundary.",
    ),
    Setting(
        "batch_size",
        "Batch size",
        BATCH_SIZE,
        1,
        MAX_AUDIO_BATCH_SIZE,
        "Maximum equal-length chunks per inference call. Larger batches use more memory.",
    ),
)

ANALYZERS = (
    Analyzer(
        "genre-pipeline",
        "Audio",
        "Music genre / Pipeline",
        "Predict ten GTZAN genres with the Hugging Face audio-classification pipeline.",
        genre_pipeline.analyze,
        AUDIO_SETTINGS,
    ),
    Analyzer(
        "genre-step-by-step",
        "Audio",
        "Music genre / Step by step",
        "Run the same model with an explicit feature extractor, forward pass, and softmax.",
        genre_step_by_step.analyze,
        AUDIO_SETTINGS,
    ),
    Analyzer(
        "text-sentiment",
        "Text",
        "Sentiment / Pipeline",
        "Classify English text as positive or negative with DistilBERT trained on SST-2.",
        text_sentiment.analyze,
        (
            Setting(
                "top_k",
                "Top-k labels",
                text_sentiment.DEFAULT_TOP_K,
                1,
                2,
                "Show one or both sentiment scores.",
            ),
            Setting(
                "max_length",
                "Token limit",
                text_sentiment.DEFAULT_MAX_TOKENS,
                8,
                text_sentiment.MAX_TOKENS,
                "Longer text is truncated before inference.",
            ),
        ),
    ),
)


def catalog_choices(group: str) -> list[tuple[str, str]]:
    return [(analyzer.name, analyzer.id) for analyzer in ANALYZERS if analyzer.group == group]


def get_analyzer(analyzer_id: str) -> Analyzer:
    for analyzer in ANALYZERS:
        if analyzer.id == analyzer_id:
            return analyzer
    raise KeyError(f"Unknown analyzer: {analyzer_id}")
