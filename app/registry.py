"""The workbench catalog: runnable examples and their editable settings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from inspect import getmodule, getsource
from typing import Literal

from core.audio import MIN_OVERLAP_HOP_SECONDS
from core.result import AnalysisResult, ClassificationResult, TranscriptResult
from examples import (
    BATCH_SIZE,
    CHUNK_SECONDS,
    MAX_AUDIO_BATCH_SIZE,
    genre_pipeline,
    genre_step_by_step,
    image_resnet,
    image_vit,
    speech_commands,
    speech_transcription,
    text_emotion,
    text_sentiment,
    text_topic,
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
    group: Literal["Audio", "Text", "Image"]
    name: str
    description: str
    analyze: Callable[..., AnalysisResult | ClassificationResult | TranscriptResult]
    settings: tuple[Setting, ...]
    output: Literal["labels", "segments", "transcript"] = "labels"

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
        output="segments",
    ),
    Analyzer(
        "genre-step-by-step",
        "Audio",
        "Music genre / Step by step",
        "Run the same model with an explicit feature extractor, forward pass, and softmax.",
        genre_step_by_step.analyze,
        AUDIO_SETTINGS,
        output="segments",
    ),
    Analyzer(
        "speech-commands",
        "Audio",
        "Speech commands / Wav2Vec2",
        "Recognize one short command such as yes, stop, or go. Use a clip up to 3 seconds.",
        speech_commands.analyze,
        (
            Setting(
                "top_k",
                "Top-k labels",
                speech_commands.DEFAULT_TOP_K,
                1,
                speech_commands.MAX_TOP_K,
                "How many command scores to show.",
            ),
        ),
    ),
    Analyzer(
        "speech-transcription",
        "Audio",
        "Speech transcription / Whisper",
        "Transcribe an English speech clip up to 30 seconds.",
        speech_transcription.analyze,
        (
            Setting(
                "max_new_tokens",
                "Output token limit",
                speech_transcription.DEFAULT_MAX_NEW_TOKENS,
                1,
                speech_transcription.MAX_NEW_TOKENS,
                "Lower values can cut off the transcript.",
            ),
        ),
        output="transcript",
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
    Analyzer(
        "text-emotion",
        "Text",
        "Emotion / DistilRoBERTa",
        "Score seven emotion labels, including joy, sadness, and neutral.",
        text_emotion.analyze,
        (
            Setting(
                "top_k",
                "Top-k labels",
                text_emotion.DEFAULT_TOP_K,
                1,
                text_emotion.MAX_TOP_K,
                "How many emotion scores to show.",
            ),
            Setting(
                "max_length",
                "Token limit",
                text_emotion.DEFAULT_MAX_TOKENS,
                8,
                text_emotion.MAX_TOKENS,
                "Longer text is truncated before inference.",
            ),
        ),
    ),
    Analyzer(
        "text-topic",
        "Text",
        "Topic / Zero-shot",
        "Rank business, politics, science, sports, and technology with zero-shot classification.",
        text_topic.analyze,
        (
            Setting(
                "top_k",
                "Top-k labels",
                text_topic.DEFAULT_TOP_K,
                1,
                len(text_topic.TOPICS),
                "How many candidate topics to show.",
            ),
        ),
    ),
    Analyzer(
        "image-vit",
        "Image",
        "Image classification / ViT",
        "Predict ImageNet categories with a Vision Transformer.",
        image_vit.analyze,
        (
            Setting(
                "top_k",
                "Top-k labels",
                image_vit.DEFAULT_TOP_K,
                1,
                image_vit.MAX_TOP_K,
                "How many image category scores to show.",
            ),
        ),
    ),
    Analyzer(
        "image-resnet",
        "Image",
        "Image classification / ResNet-50",
        "Compare ViT against a convolutional baseline trained on the same categories.",
        image_resnet.analyze,
        (
            Setting(
                "top_k",
                "Top-k labels",
                image_resnet.DEFAULT_TOP_K,
                1,
                image_resnet.MAX_TOP_K,
                "How many image category scores to show.",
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
