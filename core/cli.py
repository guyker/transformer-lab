"""The command-line interface shared by every example: ``python -m examples.<name> FILE...``."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence

from core.result import AnalysisResult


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
