"""Command-line helpers so every example can run on its own, without the UI."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from core.result import (
    AnalysisResult,
    AnnotatedImageResult,
    AudioResult,
    ClassificationResult,
    GalleryResult,
    HighlightResult,
    ImageResult,
    PlotResult,
    TableResult,
    TextResult,
)


def describe(result: object, output: str | None = None) -> str:
    """Return a plain-text view of any result; images and audio are written to ``output``."""
    if isinstance(result, ClassificationResult):
        return "\n".join(f"{p.label}: {p.score:.1%}" for p in result.overall)
    if isinstance(result, TextResult):
        return "\n".join(filter(None, [result.text or "(no text)", result.summary]))
    if isinstance(result, HighlightResult):
        marked = "".join(
            text if label is None else f"[{text}]({label})" for text, label in result.spans
        )
        return "\n".join(filter(None, [marked, result.summary]))
    if isinstance(result, TableResult):
        lines = [" | ".join(result.headers)]
        lines += [" | ".join(str(value) for value in row) for row in result.rows]
        return "\n".join(filter(None, [*lines, result.summary]))
    if isinstance(result, PlotResult):
        lines = [", ".join(f"{key}={value}" for key, value in row.items()) for row in result.rows]
        return "\n".join(filter(None, [*lines, result.summary]))
    if isinstance(result, GalleryResult):
        return "\n".join(caption for _, caption in result.items)
    if isinstance(result, AnnotatedImageResult):
        return "\n".join(
            filter(None, [*(label for _, label in result.annotations), result.summary])
        )
    if isinstance(result, ImageResult):
        from PIL import Image

        path = Path(output or "output.png")
        image = result.image
        (image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))).save(path)
        return "\n".join(filter(None, [f"saved {path}", result.summary]))
    if isinstance(result, AudioResult):
        import soundfile as sf

        path = Path(output or "output.wav")
        sf.write(path, np.asarray(result.waveform, dtype=np.float32), result.sampling_rate)
        return "\n".join(filter(None, [f"saved {path}", result.summary]))
    raise TypeError(f"Unsupported result type: {type(result).__name__}")


def run_single_cli(
    analyze: Callable[..., object],
    description: str,
    *input_names: str,
    argv: Sequence[str] | None = None,
    **defaults: int | float | str | bool,
) -> None:
    """Parse ``input_names`` as positional arguments and ``defaults`` as ``--options``."""
    parser = argparse.ArgumentParser(description=description)
    for name in input_names:
        parser.add_argument(name)
    for name, default in defaults.items():
        flag = f"--{name.replace('_', '-')}"
        if isinstance(default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=default)
        else:
            parser.add_argument(flag, type=type(default), default=default)
    parser.add_argument("--output", help="where to save an image or audio result")
    args = vars(parser.parse_args(argv))
    output = args.pop("output")
    inputs = [args.pop(name) for name in input_names]
    try:
        result = analyze(*inputs, **args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    # Windows consoles default to a legacy code page; reconfigure so Hebrew, Hindi, etc. print.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(describe(result, output))


def run_cli(
    analyze: Callable[..., AnalysisResult], description: str, argv: Sequence[str] | None = None
) -> int:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("audio", nargs="+", help="audio file(s): .wav, .flac or .mp3")
    parser.add_argument("--top-k", type=int, default=5, help="how many labels to show")
    parser.add_argument(
        "--overlap-seconds",
        type=float,
        default=0.0,
        help="overlap in seconds; each overlapping chunk must advance by at least one second",
    )
    args = parser.parse_args(argv)

    exit_code = 0
    for path in args.audio:
        print(f"\n=== {path} ===")
        try:
            print(analyze(path, top_k=args.top_k, overlap_seconds=args.overlap_seconds).to_text())
        except (OSError, ValueError) as error:
            print(f"error: {error}")
            exit_code = 1
    return exit_code
