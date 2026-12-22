from __future__ import annotations

import shutil

import numpy as np
import pytest

from core.audio import (
    SUPPORTED_EXTENSIONS,
    _load_with_ffmpeg,
    chunk_audio,
    chunk_batches,
    load_audio,
)


@pytest.mark.parametrize("extension", SUPPORTED_EXTENSIONS)
def test_load_audio_decodes_to_mono_16k(make_audio_file, extension):
    audio = load_audio(make_audio_file(extension, seconds=3.0), sampling_rate=16_000)

    assert audio.ndim == 1
    assert audio.dtype == np.float32
    # MP3 adds encoder padding of a few ms, hence the tolerance.
    assert abs(len(audio) / 16_000 - 3.0) < 0.1
    assert 0.1 < np.abs(audio).max() <= 1.0


def test_load_audio_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "nope.wav")


def test_load_audio_undecodable_file(tmp_path):
    bogus = tmp_path / "bogus.mp3"
    bogus.write_bytes(b"this is not audio" * 100)
    with pytest.raises(ValueError):
        load_audio(bogus)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_ffmpeg_fallback_decoder(make_audio_file):
    audio = _load_with_ffmpeg(make_audio_file(".mp3", seconds=3.0), 16_000)
    assert audio.dtype == np.float32
    assert abs(len(audio) / 16_000 - 3.0) < 0.1


def seconds(chunks):
    return [(c.start, c.end) for c in chunks]


def test_chunk_audio_splits_and_merges_short_tail():
    sr = 100
    # 65 s -> 30 + 30 + 5: the 5 s tail is kept (not shorter than min_last_seconds).
    assert seconds(chunk_audio(np.zeros(65 * sr), sr, 30, 5)) == [(0, 30), (30, 60), (60, 65)]
    # 62 s -> the 2 s tail is merged into the previous chunk.
    assert seconds(chunk_audio(np.zeros(62 * sr), sr, 30, 5)) == [(0, 30), (30, 62)]


def test_chunk_audio_short_input_is_one_chunk():
    chunks = chunk_audio(np.ones(250), 100, 30, 5)
    assert seconds(chunks) == [(0, 2.5)]
    assert len(chunks[0].audio) == 250


def test_chunk_audio_rejects_non_positive_length():
    with pytest.raises(ValueError):
        chunk_audio(np.zeros(10), 10, 0)


def test_chunk_audio_overlap_covers_audio_without_an_overlap_only_tail():
    audio = np.arange(65)
    chunks = chunk_audio(audio, 1, 30, overlap_seconds=5)

    assert seconds(chunks) == [(0, 30), (25, 55), (50, 65)]
    np.testing.assert_array_equal(chunks[0].audio[-5:], chunks[1].audio[:5])
    assert seconds(chunk_audio(np.zeros(30), 1, 30, overlap_seconds=5)) == [(0, 30)]
    assert seconds(chunk_audio(np.zeros(57), 1, 30, overlap_seconds=5)) == [(0, 30), (25, 57)]


@pytest.mark.parametrize("overlap", [-1, 30, 31, float("nan")])
def test_chunk_audio_rejects_invalid_overlap(overlap):
    with pytest.raises(ValueError, match="overlap"):
        chunk_audio(np.zeros(60), 1, 30, overlap_seconds=overlap)


def test_chunk_audio_rejects_overlap_rounded_to_chunk_size():
    with pytest.raises(ValueError, match="sample"):
        chunk_audio(np.zeros(60), 1, 30, overlap_seconds=29.9)


def test_chunk_audio_rejects_near_total_overlap_at_model_sample_rate():
    audio = np.zeros(31 * 16_000, dtype=np.float32)
    with pytest.raises(ValueError, match="at least one second"):
        chunk_audio(audio, overlap_seconds=30 - 1 / 16_000)

    assert seconds(chunk_audio(audio, overlap_seconds=29)) == [(0, 31)]


def test_chunk_batches_limits_size_and_does_not_pad_short_chunks():
    chunks = chunk_audio(np.zeros(95), 1, 30, overlap_seconds=5)
    assert [[len(chunk.audio) for chunk in batch] for batch in chunk_batches(chunks, 2)] == [
        [30, 30],
        [30],
        [20],
    ]
