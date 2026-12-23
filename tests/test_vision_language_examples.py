"""Vision + language examples: fast checks of validation and helpers, plus slow real-model runs."""

from __future__ import annotations

import pytest
from PIL import Image, ImageDraw, ImageFont

from examples.vision_language import captioning, image_search, ocr, visual_qa

CATS_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"


def test_image_search_accepts_a_list_or_a_comma_separated_string():
    assert image_search.image_paths(" a.jpg, ,b.png ") == ["a.jpg", "b.png"]
    assert image_search.image_paths(["a.jpg", " ", "b.png"]) == ["a.jpg", "b.png"]
    with pytest.raises(ValueError, match="at least one"):
        image_search.image_paths(" , ")
    with pytest.raises(ValueError, match="at most"):
        image_search.image_paths([f"{i}.jpg" for i in range(image_search.MAX_IMAGES + 1)])


@pytest.mark.parametrize(
    ("analyze", "args"),
    [
        (captioning.analyze, ("missing.jpg", 4)),
        (captioning.analyze, ("missing.jpg", 30, 0)),
        (ocr.analyze, ("missing.jpg", "typewriter")),
        (ocr.analyze, ("missing.jpg", "printed", ocr.MAX_NEW_TOKENS + 1)),
        (visual_qa.analyze, ("missing.jpg", "  ")),
        (visual_qa.analyze, ("missing.jpg", "What?", 0)),
        (image_search.analyze, (["missing.jpg"], " ")),
    ],
)
def test_invalid_inputs_are_rejected_before_loading(analyze, args):
    with pytest.raises(ValueError):
        analyze(*args)


@pytest.fixture(scope="module")
def cats_path():
    from app.samples import fetch

    return fetch(CATS_URL)


@pytest.fixture
def text_line_path(tmp_path):
    path = tmp_path / "line.png"
    image = Image.new("RGB", (480, 64), "white")
    ImageDraw.Draw(image).text(
        (12, 8), "HELLO WORLD", fill="black", font=ImageFont.load_default(40)
    )
    image.save(path)
    return str(path)


@pytest.mark.slow
def test_captioning_mentions_cats(cats_path):
    result = captioning.analyze(cats_path)
    assert "cat" in result.text.lower()


@pytest.mark.slow
def test_printed_ocr_reads_a_rendered_line(text_line_path):
    result = ocr.analyze(text_line_path, style="printed")
    assert "HELLO" in result.text.upper()


@pytest.mark.slow
def test_visual_qa_counts_two_cats(cats_path):
    result = visual_qa.analyze(cats_path, "How many cats are there?", top_k=3)
    assert result.overall[0].label == "2"
    assert len(result.overall) == 3


@pytest.mark.slow
def test_image_search_ranks_the_matching_image_first(cats_path, tmp_path):
    blank = tmp_path / "blue.png"
    Image.new("RGB", (224, 224), (20, 40, 220)).save(blank)
    result = image_search.analyze([str(blank), cats_path], "two cats lying on a couch")
    assert len(result.items) == 2
    assert result.items[0][1].startswith("1. ") and "blue.png" not in result.items[0][1]
