"""Command-line helpers for standalone classification and transcription examples."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence

from core.result import AnalysisResult, ClassificationResult, TranscriptResult


def run_single_cli(
    analyze: Callable[..., ClassificationResult | TranscriptResult],
    description: str,
    input_name: str,
    **defaults: int,
) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(input_name)
    for name, default in defaults.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=default)
    args = vars(parser.parse_args())
    source = args.pop(input_name)
    try:
        result = analyze(source, **args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if isinstance(result, TranscriptResult):
        print(result.text or "No speech transcribed.")
    else:
        for prediction in result.overall:
            print(f"{prediction.label}: {prediction.score:.1%}")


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
