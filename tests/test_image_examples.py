"""Image examples: fast checks of validation and helpers, plus slow runs of the real models."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from examples.image import (
    age,
    depth,
    face_expression,
    object_detection,
    open_vocab_detection,
    segmentation,
    super_resolution,
    zero_shot,
)

CATS_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"


def test_zero_shot_labels_are_cleaned_and_validated():
    assert zero_shot.parse_labels(" cat, dog,, cat ,bird ") == ["cat", "dog", "bird"]
    with pytest.raises(ValueError, match="at least two"):
        zero_shot.parse_labels("cat, , cat")
    with pytest.raises(ValueError, match="at most"):
        zero_shot.parse_labels(",".join(f"l{i}" for i in range(zero_shot.MAX_LABELS + 1)))


def test_zero_shot_prompt_template_needs_one_placeholder():
    assert zero_shot.build_prompts(["cat"], "a {} photo") == ["a cat photo"]
    for template in ("a photo", "{} and {}"):
        with pytest.raises(ValueError, match="exactly once"):
            zero_shot.build_prompts(["cat"], template)


def test_open_vocab_queries_are_validated():
    assert open_vocab_detection.parse_queries("cat, remote control, cat") == [
        "cat",
        "remote control",
    ]
    with pytest.raises(ValueError, match="at least one"):
        open_vocab_detection.parse_queries(" , ")


def test_boxes_are_rounded_and_clamped_to_the_image():
    assert object_detection.pixel_box([-3.2, 4.6, 120.4, 99.9], 100, 80) == (0, 5, 99, 79)


def test_segmentation_masks_drop_small_classes_largest_first():
    label_map = np.zeros((10, 10), dtype=np.int64)
    label_map[:3] = 2  # 30%
    label_map[9, 9] = 5  # 1%
    masks = segmentation.class_masks(label_map, {0: "wall", 2: "sky", 5: "bed "}, min_area=2)
    assert [label for _, label in masks] == ["wall 69%", "sky 30%"]
    assert masks[1][0].sum() == 30 and set(np.unique(masks[1][0])) == {0, 1}
    assert len(segmentation.class_masks(label_map, {0: "a", 2: "b", 5: "bed "}, 0)) == 3


@pytest.mark.parametrize("colormap", depth.COLORMAPS)
def test_depth_colormap_makes_near_bright(colormap):
    picture = depth.colorize(np.array([[0.0, 0.5, 2.0]]), colormap)
    assert picture.shape == (1, 3, 3) and picture.dtype == np.uint8
    brightness = picture.astype(int).sum(axis=-1)[0]
    assert brightness[0] < brightness[1] < brightness[2]
    assert depth.colorize(np.ones((2, 2)), colormap).shape == (2, 2, 3)  # flat input


def test_super_resolution_shrinks_only_large_inputs():
    assert super_resolution.fit_within(Image.new("RGB", (640, 480)), 320).size == (320, 240)
    small = Image.new("RGB", (100, 50))
    assert super_resolution.fit_within(small, 320) is small


@pytest.mark.parametrize(
    ("analyze", "kwargs"),
    [
        (face_expression.analyze, {"top_k": 0}),
        (age.analyze, {"top_k": age.MAX_TOP_K + 1}),
        (zero_shot.analyze, {"labels": "cat"}),
        (object_detection.analyze, {"threshold": 0.99}),
        (object_detection.analyze, {"max_objects": 0}),
        (open_vocab_detection.analyze, {"threshold": 0.0}),
        (segmentation.analyze, {"min_area": 50.0}),
        (depth.analyze, {"colormap": "rainbow"}),
        (super_resolution.analyze, {"max_side": 4096}),
    ],
)
def test_invalid_settings_are_rejected_before_loading(analyze, kwargs):
    with pytest.raises(ValueError):
        analyze("missing.jpg", **kwargs)


@pytest.fixture(scope="module")
def cats_path():
    from app.samples import fetch

    return fetch(CATS_URL)


@pytest.fixture
def face_like_path(tmp_path):
    # A synthetic stand-in for a face; the slow tests check the output contract, not accuracy.
    path = tmp_path / "face.png"
    yy, xx = np.mgrid[0:224, 0:224]
    skin = np.stack([200 - yy // 4, 160 - xx // 8, 140 + 0 * xx], axis=-1).astype(np.uint8)
    Image.fromarray(skin).save(path)
    return str(path)


@pytest.mark.slow
@pytest.mark.parametrize(("module", "count"), [(face_expression, 7), (age, 9)])
def test_face_classifiers_return_all_classes(module, face_like_path, count):
    result = module.analyze(face_like_path, top_k=count)
    assert len({p.label for p in result.overall}) == count
    assert sum(p.score for p in result.overall) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.slow
def test_zero_shot_picks_cat(cats_path):
    result = zero_shot.analyze(cats_path, labels="car, cat, airplane")
    assert result.top.label == "cat"
    assert sum(p.score for p in result.overall) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize("module", [object_detection, open_vocab_detection])
def test_detectors_find_the_cats(module, cats_path):
    result = module.analyze(cats_path)
    cats = [box for box, label in result.annotations if label.startswith("cat ")]
    assert len(cats) >= 2
    for x0, y0, x1, y1 in cats:
        assert 0 <= x0 < x1 < 640 and 0 <= y0 < y1 < 480


@pytest.mark.slow
def test_segmentation_masks_cover_the_image(cats_path):
    result = segmentation.analyze(cats_path, min_area=0.0)
    total = sum(mask for mask, _ in result.annotations)
    assert total.shape == (480, 640) and (total == 1).all()


@pytest.mark.slow
def test_depth_puts_the_bottom_closer_than_the_top(cats_path):
    result = depth.analyze(cats_path, colormap="gray")
    gray = np.asarray(result.image)[..., 0].astype(float)
    assert gray.shape == (480, 640)
    assert gray[-60:].mean() > gray[:60].mean()  # the couch front is nearer than the back


@pytest.mark.slow
def test_super_resolution_doubles_the_shrunk_input(cats_path):
    result = super_resolution.analyze(cats_path, max_side=160)
    assert result.image.size == (320, 240)
    assert "640×480" in result.summary
