"""Result types every example returns, plus duration-weighted aggregation for audio segments.

The UI chooses a display from the result type, so an example only has to fill one of these in.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from core.audio import Chunk


@dataclass(frozen=True)
class Prediction:
    label: str
    score: float  # probability in [0, 1]


@dataclass(frozen=True)
class SegmentResult:
    start: float  # seconds
    end: float  # seconds
    predictions: list[Prediction]  # best first


@dataclass(frozen=True)
class ClassificationResult:
    """Scores for an input that does not have a segment timeline."""

    characteristic: str
    model_id: str
    device: str
    elapsed_seconds: float
    overall: list[Prediction]

    @property
    def top(self) -> Prediction:
        return self.overall[0]


@dataclass(frozen=True)
class TextResult:
    """Generated or extracted text: a transcript, summary, translation, caption or answer."""

    model_id: str
    device: str
    elapsed_seconds: float
    text: str
    summary: str = ""  # optional one-line note shown under the text, e.g. detected language


@dataclass(frozen=True)
class HighlightResult:
    """Text split into spans; labelled spans are highlighted (entities, answers, tokens)."""

    model_id: str
    device: str
    elapsed_seconds: float
    spans: list[tuple[str, str | None]]
    summary: str = ""


@dataclass(frozen=True)
class ImageResult:
    """A generated or transformed image (depth map, upscaled image, attention heatmap)."""

    model_id: str
    device: str
    elapsed_seconds: float
    image: Any  # PIL.Image.Image or an HxW(xC) numpy array
    summary: str = ""


# A box is (x_min, y_min, x_max, y_max) in pixels; a mask is an HxW array of 0/1 values.
Annotation = tuple[tuple[int, int, int, int] | Any, str]


@dataclass(frozen=True)
class AnnotatedImageResult:
    """The input image with labelled boxes or masks drawn on top (detection, segmentation)."""

    model_id: str
    device: str
    elapsed_seconds: float
    image: Any
    annotations: list[Annotation]
    summary: str = ""


@dataclass(frozen=True)
class AudioResult:
    """A generated waveform (text to speech, music)."""

    model_id: str
    device: str
    elapsed_seconds: float
    sampling_rate: int
    waveform: Any  # 1-D float32 numpy array in [-1, 1]
    summary: str = ""


@dataclass(frozen=True)
class TableResult:
    """Rows of values, e.g. timestamped transcript lines or token lists."""

    model_id: str
    device: str
    elapsed_seconds: float
    headers: list[str]
    rows: list[list[Any]]
    summary: str = ""


@dataclass(frozen=True)
class GalleryResult:
    """Images with captions, in display order (e.g. ranked image search results)."""

    model_id: str
    device: str
    elapsed_seconds: float
    items: list[tuple[Any, str]]  # (image or file path, caption)
    summary: str = ""


@dataclass(frozen=True)
class PlotResult:
    """Points for a line or scatter chart; ``rows`` are dicts with ``x``/``y``/series keys."""

    model_id: str
    device: str
    elapsed_seconds: float
    rows: list[dict[str, Any]]
    x: str
    y: str
    series: str | None = None
    summary: str = ""


Result = (
    ClassificationResult
    | TextResult
    | HighlightResult
    | ImageResult
    | AnnotatedImageResult
    | AudioResult
    | TableResult
    | GalleryResult
    | PlotResult
)


@dataclass(frozen=True)
class AnalysisResult:
    characteristic: str  # e.g. "genre"
    model_id: str
    device: str
    audio_seconds: float
    elapsed_seconds: float
    overall: list[Prediction]  # best first, aggregated over all segments
    segments: list[SegmentResult] = field(default_factory=list)

    @property
    def top(self) -> Prediction:
        return self.overall[0]

    def to_text(self) -> str:
        lines = [
            f"{self.characteristic} | model: {self.model_id} | device: {self.device}",
            f"audio: {self.audio_seconds:.1f}s in {len(self.segments)} segment(s), "
            f"analyzed in {self.elapsed_seconds:.2f}s",
            "",
            "Overall:",
            *(f"  {p.label:<12} {p.score:6.1%}  {'#' * round(p.score * 30)}" for p in self.overall),
        ]
        if len(self.segments) > 1:
            lines += ["", "Per segment:"]
            lines += [
                f"  {s.start:7.1f}s - {s.end:7.1f}s  "
                + ", ".join(f"{p.label} {p.score:.0%}" for p in s.predictions[:3])
                for s in self.segments
            ]
        return "\n".join(lines)


def top_k(probabilities: Mapping[str, float], k: int) -> list[Prediction]:
    """Turn a ``{label: probability}`` mapping into the ``k`` best predictions."""
    best = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)[: max(k, 1)]
    return [Prediction(label, float(score)) for label, score in best]


def aggregate(
    chunks: Sequence[Chunk], segment_probabilities: Sequence[Mapping[str, float]]
) -> dict[str, float]:
    """Average per-segment probabilities, weighted by segment duration.

    Weighting matters only for the last segment, which may be shorter or longer than the rest.
    """
    if not chunks or len(chunks) != len(segment_probabilities):
        raise ValueError("Need one probability mapping per chunk (and at least one chunk)")
    weights = [chunk.end - chunk.start for chunk in chunks]
    total = sum(weights)
    labels = segment_probabilities[0].keys()
    return {
        label: sum(
            w * probs[label] for w, probs in zip(weights, segment_probabilities, strict=True)
        )
        / total
        for label in labels
    }


def build_result(
    *,
    characteristic: str,
    model_id: str,
    device: str,
    chunks: Sequence[Chunk],
    segment_probabilities: Sequence[Mapping[str, float]],
    top_k_count: int,
    elapsed_seconds: float,
) -> AnalysisResult:
    """Package per-chunk ``{label: probability}`` mappings into an ``AnalysisResult``."""
    overall = aggregate(chunks, segment_probabilities)
    return AnalysisResult(
        characteristic=characteristic,
        model_id=model_id,
        device=device,
        audio_seconds=chunks[-1].end,
        elapsed_seconds=elapsed_seconds,
        overall=top_k(overall, top_k_count),
        segments=[
            SegmentResult(chunk.start, chunk.end, top_k(probs, top_k_count))
            for chunk, probs in zip(chunks, segment_probabilities, strict=True)
        ],
    )
