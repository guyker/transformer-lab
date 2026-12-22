"""Load FLAC / MP3 / WAV files as mono float32 audio at a target sample rate, and chunk it.

Decoding uses ``soundfile`` (libsndfile >= 1.1 reads WAV, FLAC and MP3). If libsndfile
cannot decode a file (e.g. an unusual MP3), we fall back to the ``ffmpeg`` command-line
tool when it is on PATH. Resampling uses ``soxr`` (high quality, fast).
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

SUPPORTED_EXTENSIONS = (".wav", ".flac", ".mp3")
MIN_OVERLAP_HOP_SECONDS = 1


def load_audio(path: str | Path, sampling_rate: int = 16_000) -> np.ndarray:
    """Return the file as a 1-D float32 array in [-1, 1], mono, at ``sampling_rate`` Hz."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        audio, file_rate = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)  # (frames, channels) -> mono
    except (sf.LibsndfileError, RuntimeError) as sf_error:
        if shutil.which("ffmpeg") is None:
            raise ValueError(
                f"Could not decode {path.name} with libsndfile ({sf_error}). "
                "Install ffmpeg to enable the fallback decoder."
            ) from sf_error
        # ffmpeg decodes, downmixes and resamples in one go.
        audio, file_rate = _load_with_ffmpeg(path, sampling_rate), sampling_rate

    if audio.size == 0:
        raise ValueError(f"Audio file contains no samples: {path}")
    if file_rate != sampling_rate:
        audio = soxr.resample(audio, file_rate, sampling_rate)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _load_with_ffmpeg(path: Path, sampling_rate: int) -> np.ndarray:
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
        "-f", "f32le", "-ac", "1", "-ar", str(sampling_rate), "-",
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        message = proc.stderr.decode(errors="replace").strip()
        raise ValueError(f"ffmpeg could not decode {path.name}: {message}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


@dataclass(frozen=True)
class Chunk:
    """A slice of the audio plus where it sits in the original file (seconds)."""

    audio: np.ndarray
    start: float
    end: float


def chunk_audio(
    audio: np.ndarray,
    sampling_rate: int = 16_000,
    chunk_seconds: float = 30.0,
    min_last_seconds: float = 5.0,
    *,
    overlap_seconds: float = 0.0,
) -> list[Chunk]:
    """Split audio into ~``chunk_seconds`` pieces with optional overlap.

    Overlapping windows must advance by at least one second.
    A trailing piece with less than ``min_last_seconds`` of new audio is merged
    into the previous chunk instead of being classified on its own.
    """
    if sampling_rate <= 0:
        raise ValueError("sampling_rate must be positive")
    if not isfinite(chunk_seconds) or chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be positive")
    if not isfinite(overlap_seconds) or not 0 <= overlap_seconds < chunk_seconds:
        raise ValueError("overlap_seconds must be non-negative and less than chunk_seconds")
    if not isfinite(min_last_seconds) or min_last_seconds < 0:
        raise ValueError("min_last_seconds must be non-negative")
    size = int(round(chunk_seconds * sampling_rate))
    overlap = int(round(overlap_seconds * sampling_rate))
    min_last = int(round(min_last_seconds * sampling_rate))
    if size < 1 or overlap >= size:
        raise ValueError("chunk and overlap lengths must differ by at least one sample")
    hop = size - overlap
    if overlap and hop < MIN_OVERLAP_HOP_SECONDS * sampling_rate:
        raise ValueError("Overlapping chunks must advance by at least one second; reduce overlap.")

    bounds = []
    start = 0
    while start < len(audio):
        end = min(start + size, len(audio))
        bounds.append([start, end])
        if end == len(audio):
            break
        start += hop
    if len(bounds) > 1 and bounds[-1][1] - bounds[-2][1] < min_last:
        tail = bounds.pop()
        bounds[-1][1] = tail[1]

    return [
        Chunk(audio=audio[s:e], start=s / sampling_rate, end=e / sampling_rate) for s, e in bounds
    ]


def chunk_batches(chunks: Sequence[Chunk], batch_size: int) -> Iterator[Sequence[Chunk]]:
    """Yield bounded batches of equal-length chunks, without padding."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    start = 0
    while start < len(chunks):
        end = start + 1
        while (
            end < len(chunks)
            and end - start < batch_size
            and len(chunks[end].audio) == len(chunks[start].audio)
        ):
            end += 1
        yield chunks[start:end]
        start = end
