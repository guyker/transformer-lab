from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

FILE_RATE = 44_100


def tone(seconds: float, rate: int = FILE_RATE, freq: float = 440.0) -> np.ndarray:
    """A stereo sine tone with a little noise -- synthetic, so no copyright concerns."""
    t = np.arange(int(seconds * rate)) / rate
    mono = 0.3 * np.sin(2 * np.pi * freq * t)
    mono += 0.02 * np.random.default_rng(0).standard_normal(t.size)
    return np.stack([mono, mono], axis=1).astype(np.float32)


@pytest.fixture
def make_audio_file(tmp_path):
    """Write a synthetic tone as .wav / .flac / .mp3 and return its path."""

    def _make(extension: str, seconds: float = 3.0, rate: int = FILE_RATE):
        path = tmp_path / f"tone{extension}"
        sf.write(path, tone(seconds, rate), rate, format=extension.lstrip(".").upper())
        return path

    return _make
