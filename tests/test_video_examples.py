"""Video examples: fast checks of frame sampling and validation, plus slow real-model runs."""

from __future__ import annotations

import av
import numpy as np
import pytest

from examples.video import action, zero_shot

SPAGHETTI_URL = (
    "https://huggingface.co/datasets/nielsr/video-demo/resolve/main/eating_spaghetti.mp4"
)


@pytest.fixture
def make_video(tmp_path):
    """Write a synthetic clip whose frame i is filled with brightness 10 * i."""

    def _make(frames: int):
        path = tmp_path / f"clip{frames}.mp4"
        with av.open(str(path), "w") as container:
            stream = container.add_stream("mpeg4", rate=10, width=64, height=64)
            for i in range(frames):
                pixels = np.full((64, 64, 3), 10 * i, dtype=np.uint8)
                container.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
            container.mux(stream.encode())
        return str(path)

    return _make


@pytest.mark.parametrize("module", [action, zero_shot])
def test_frames_are_spread_over_the_whole_clip(module, make_video):
    frames = module.sample_frames(make_video(20), 5)
    brightness = [round(np.asarray(frame).mean() / 10) for frame in frames]
    assert brightness == [0, 5, 10, 14, 19]


def test_short_clips_repeat_the_last_frame(make_video):
    frames = action.sample_frames(make_video(3), 8)
    assert len(frames) == 8
    assert np.asarray(frames[-1]).mean() == pytest.approx(np.asarray(frames[2]).mean())


def test_zero_shot_labels_are_cleaned_and_validated():
    assert zero_shot.parse_labels(" eating, ,dancing, eating ") == ["eating", "dancing"]
    with pytest.raises(ValueError, match="at least two"):
        zero_shot.parse_labels("eating")
    with pytest.raises(ValueError, match="at most"):
        zero_shot.parse_labels(",".join(f"l{i}" for i in range(zero_shot.MAX_LABELS + 1)))


def test_invalid_top_k_is_rejected_before_loading():
    with pytest.raises(ValueError):
        action.analyze("missing.mp4", top_k=0)


@pytest.fixture(scope="module")
def spaghetti_path():
    from app.samples import fetch

    return fetch(SPAGHETTI_URL)


@pytest.mark.slow
def test_action_recognises_eating_spaghetti(spaghetti_path):
    result = action.analyze(spaghetti_path, top_k=3)
    assert result.overall[0].label == "eating spaghetti"
    assert len(result.overall) == 3


@pytest.mark.slow
def test_zero_shot_video_picks_eating(spaghetti_path):
    result = zero_shot.analyze(spaghetti_path, "eating, playing guitar, riding a bike")
    assert result.overall[0].label == "eating"
    assert sum(p.score for p in result.overall) == pytest.approx(1.0, abs=1e-3)
