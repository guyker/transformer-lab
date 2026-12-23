"""Generation examples: fast checks of validation; ``-m slow`` runs the real models."""

from __future__ import annotations

import pytest

from examples.generation import chat, model_size, story


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: story.analyze(""), "Enter"),
        (lambda: story.analyze("Once", top_p=0.0), "Top-p"),
        (lambda: story.analyze("Once", max_new_tokens=0), "Max new tokens"),
        (lambda: chat.analyze("Hi", system_prompt=" "), "system prompt"),
        (lambda: chat.analyze("Hi", temperature=-1.0), "Temperature"),
        (lambda: model_size.analyze("Hi", max_new_tokens=10_000), "Max new tokens"),
    ],
)
def test_invalid_input_is_rejected_before_loading_a_model(call, message):
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.slow
def test_story_starts_with_the_prompt_and_the_seed_makes_it_repeatable():
    prompt = "Once upon a time, a small robot"
    first = story.analyze(prompt, max_new_tokens=20, seed=3)
    second = story.analyze(prompt, max_new_tokens=20, seed=3)

    assert first.text.startswith(prompt)
    assert len(first.text) > len(prompt)
    assert first.text == second.text


@pytest.mark.slow
def test_chat_template_wraps_the_turns_in_special_tokens():
    tokenizer, _ = chat.load_model()

    prompt = chat.build_prompt(tokenizer, "Be brief.", "Hello")

    assert prompt.count("<|im_start|>") == 3  # system, user and the assistant header
    assert prompt.rstrip().endswith("<|im_start|>assistant")


@pytest.mark.slow
def test_chat_answers_without_template_tokens():
    result = chat.analyze("What is the capital of France?", temperature=0.0, max_new_tokens=30)

    assert "Paris" in result.text
    assert "<|im_" not in result.text


@pytest.mark.slow
def test_model_size_compares_both_models():
    result = model_size.analyze("Name a colour.", max_new_tokens=8)

    assert result.headers == model_size.HEADERS
    assert [row[0] for row in result.rows] == [
        "SmolLM2-135M-Instruct",
        "SmolLM2-360M-Instruct",
    ]
    assert all(row[3] > 0 and row[4] for row in result.rows)
