"""Language examples: fast checks of validation and helpers; ``-m slow`` runs the real models."""

from __future__ import annotations

import pandas as pd
import pytest
import torch

from app.catalog.language import AMAZON, ARTICLE, PLANETS
from examples.language import instructions, question_answering, summarization, table_qa, translation


def test_best_span_stays_inside_the_context_and_respects_the_length_limit():
    start = torch.tensor([0.9, 0.05, 0.03, 0.02])
    end = torch.tensor([0.9, 0.02, 0.03, 0.05])
    allowed = torch.tensor([False, True, True, True])  # token 0 is the question

    first, last, score = question_answering.best_span(start, end, allowed, max_tokens=2)

    assert (first, last) == (1, 2)
    assert score == pytest.approx(0.05 * 0.03)


def test_table_accepts_csv_text_and_csv_files(tmp_path):
    from_text = table_qa.to_frame(PLANETS)
    path = tmp_path / "planets.csv"
    path.write_text(PLANETS, encoding="utf-8")

    assert list(from_text.columns) == ["Planet", "Moons", "Diameter (km)"]
    assert from_text.iat[0, 1] == "0"  # strings, not numbers
    pd.testing.assert_frame_equal(table_qa.to_frame(str(path)), from_text)


def test_table_aggregation_applies_the_operator():
    assert table_qa.aggregate("SUM", ["1", "2"]) == "3"
    assert table_qa.aggregate("AVERAGE", ["4,000", "6,000"]) == "5000"
    assert table_qa.aggregate("COUNT", ["Mercury", "Venus"]) == "2"
    assert table_qa.aggregate("NONE", ["Saturn"]) == "Saturn"
    assert table_qa.aggregate("SUM", ["Saturn"]) == "Saturn"  # not numeric: list the cells


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: summarization.analyze("  "), "Enter text"),
        (lambda: summarization.analyze("text", min_length=50, max_length=40), "Minimum"),
        (lambda: translation.analyze("Hello", target="Klingon"), "Target"),
        (lambda: instructions.analyze("Hi", temperature=3.0), "Temperature"),
        (lambda: question_answering.analyze("context", " "), "question"),
        (lambda: table_qa.analyze(PLANETS, ""), "question"),
        (lambda: table_qa.analyze("missing.csv", "Which?"), "not found"),
    ],
)
def test_invalid_input_is_rejected_before_loading_a_model(call, message):
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.slow
def test_summary_is_shorter_than_the_article():
    result = summarization.analyze(ARTICLE, min_length=10, max_length=60)

    assert "Eiffel" in result.text
    assert len(result.text.split()) < len(ARTICLE.split())
    assert "compression" in result.summary


@pytest.mark.slow
@pytest.mark.parametrize(
    ("target", "word"), [("German", "Bahnhof"), ("French", "gare"), ("Spanish", "estación")]
)
def test_translation_uses_the_chosen_language(target, word):
    result = translation.analyze("Where is the train station?", target=target)

    assert word in result.text
    assert result.model_id == translation.MODEL_IDS[target]


@pytest.mark.slow
def test_translation_to_hebrew_writes_hebrew_letters():
    result = translation.analyze("Where is the train station?", target="Hebrew")

    assert any("\u0590" <= character <= "\u05ff" for character in result.text)


@pytest.mark.slow
def test_instruction_model_classifies_sentiment():
    result = instructions.analyze(
        "Is this review positive or negative? The food was cold and the waiter was rude."
    )

    assert result.text.lower() == "negative"


@pytest.mark.slow
def test_question_answering_highlights_the_answer():
    result = question_answering.analyze(AMAZON, "Which country contains most of the rainforest?")

    answers = [(text, label) for text, label in result.spans if label]
    assert len(answers) == 1
    assert answers[0][0] == "Brazil"
    assert answers[0][1].startswith("answer ")
    assert "".join(text for text, _ in result.spans) == AMAZON


@pytest.mark.slow
def test_table_qa_finds_the_planet_with_most_moons():
    frame = table_qa.to_frame(PLANETS)

    result = table_qa.analyze(frame, "Which planet has the most moons?")

    assert result.text.splitlines()[0] == "Saturn"
    assert "Aggregation:" in result.text
