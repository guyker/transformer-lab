"""Under-the-hood examples: fast checks of the pure helpers, plus slow real-model runs."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from examples.internals import (
    attention,
    embedding_map,
    next_token,
    sampling,
    similarity,
    tokenizer,
)


def test_whitespace_inside_tokens_is_made_visible():
    assert next_token.readable(" Paris") == "␣Paris"
    assert next_token.readable("\n\t") == "↵⇥"
    assert next_token.readable("") == "(empty)"


def test_sampling_filters_apply_temperature_then_top_k_then_top_p():
    logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    stages = sampling.filter_distribution(logits, temperature=1.0, top_k=3, top_p=0.7)
    assert torch.allclose(stages["raw"], stages["tempered"])
    assert stages["keep_k"].tolist() == [True, True, True, False]
    assert stages["keep_p"].tolist() == [True, True, False, False]
    assert torch.allclose(stages["final"], torch.tensor([0.625, 0.375, 0.0, 0.0]))

    cold = sampling.filter_distribution(logits, temperature=0.5, top_k=0, top_p=1.0)
    assert cold["tempered"][0] > cold["raw"][0]  # a low temperature sharpens
    assert cold["keep_p"].all()  # both filters switched off

    tiny_p = sampling.filter_distribution(logits, temperature=1.0, top_k=0, top_p=0.01)
    assert tiny_p["keep_p"].tolist() == [True, False, False, False]


def test_candidate_sentences_are_one_per_line():
    assert similarity.parse_candidates(" a \n\n b\n") == ["a", "b"]
    with pytest.raises(ValueError, match="at least one"):
        similarity.parse_candidates("\n  \n")


def test_embedding_map_reads_optional_group_prefixes():
    items = embedding_map.parse_items("fruit: apple\nbanana\nratio 3:2\n\nhttp: link\n")
    assert items == [
        ("fruit", "apple"),
        (embedding_map.NO_GROUP, "banana"),
        ("ratio 3", "2"),
        ("http", "link"),
    ]
    with pytest.raises(ValueError, match="at least"):
        embedding_map.parse_items("a\nb")


def test_pca_keeps_the_directions_of_largest_spread():
    rng = np.random.default_rng(0)
    vectors = np.zeros((50, 5))
    vectors[:, 0] = rng.normal(0, 10, 50)
    vectors[:, 1] = rng.normal(0, 3, 50)
    vectors[:, 2:] = rng.normal(0, 0.01, (50, 3))
    coords, variance = embedding_map.project_2d(vectors)
    assert coords.shape == (50, 2)
    assert variance[0] > variance[1] and variance.sum() > 0.99
    assert abs(np.corrcoef(coords[:, 0], vectors[:, 0])[0, 1]) > 0.99


def test_attention_heatmap_has_a_cell_per_token_pair():
    weights = np.eye(4)
    image = attention.heatmap(weights, ["[CLS]", "hi", "there", "[SEP]"])
    assert image.mode == "RGB"
    assert image.width >= 4 * attention.CELL and image.height >= 4 * attention.CELL


@pytest.mark.parametrize(
    ("analyze", "args"),
    [
        (next_token.analyze, (" ",)),
        (next_token.analyze, ("Hi", 0)),
        (sampling.analyze, ("Hi", 0.0)),
        (sampling.analyze, ("Hi", 0.8, -1)),
        (sampling.analyze, ("Hi", 0.8, 50, 0.0)),
        (sampling.analyze, ("Hi", 0.8, 50, 0.9, 0)),
        (tokenizer.analyze, ("Hi", "Klingon")),
        (tokenizer.analyze, ("x" * (tokenizer.MAX_CHARACTERS + 1),)),
        (similarity.analyze, (" ", "a")),
        (attention.analyze, ("Hi", 13)),
        (attention.analyze, ("Hi", 6, 13)),
        (embedding_map.analyze, ("a\nb",)),
    ],
)
def test_invalid_inputs_are_rejected_before_loading(analyze, args):
    with pytest.raises(ValueError):
        analyze(*args)


@pytest.mark.slow
def test_next_token_probabilities_favour_a_plausible_word():
    result = next_token.analyze("The capital of France is", top_k=20)
    assert len(result.overall) == 20
    assert any(p.label.startswith("␣Paris") for p in result.overall)
    assert sum(p.score for p in result.overall) < 1.0


@pytest.mark.slow
@pytest.mark.parametrize("name", list(tokenizer.TOKENIZERS))
def test_tokenizers_cover_the_text(name):
    result = tokenizer.analyze("Tokenization isn't magic.", name)
    assert result.headers == ["#", "token", "id", "characters"]
    pieces = "".join(row[3].strip("'") for row in result.rows if row[3] != "(special)")
    assert "magic" in pieces.replace(" ", "")


@pytest.mark.slow
def test_sampling_table_shrinks_after_each_filter():
    result = sampling.analyze("Once upon a time", temperature=1.0, top_k=5, top_p=0.5, rows=10)
    assert len(result.rows) == 10
    kept_k = [row[result.headers.index("kept by top-k")] == "yes" for row in result.rows]
    kept_p = [row[result.headers.index("kept by top-p")] == "yes" for row in result.rows]
    assert sum(kept_k) == 5 and 1 <= sum(kept_p) <= sum(kept_k)
    assert all(k for k, p in zip(kept_k, kept_p, strict=True) if p)  # top-p only narrows top-k
    assert "top-k keeps 5" in result.summary


@pytest.mark.slow
def test_similarity_ranks_the_paraphrase_first():
    result = similarity.analyze(
        "How do I reset my password?",
        "The weather is sunny today.\nSteps to change your account password.\nI like pizza.",
    )
    assert "password" in " ".join(str(cell) for cell in result.rows[0])


@pytest.mark.slow
def test_attention_rows_draw_one_heatmap():
    result = attention.analyze("The cat sat on the mat.", layer=1, head=3)
    assert result.image.width >= 9 * attention.CELL  # [CLS] + 7 tokens + [SEP]


@pytest.mark.slow
def test_embedding_map_groups_similar_items():
    text = "fruit: apple\nfruit: banana\nfruit: cherry\ncar: truck\ncar: bus\ncar: taxi"
    result = embedding_map.analyze(text)
    assert all({"x", "y", "group", "text"} <= set(row) for row in result.rows)
    fruit = np.array([[r["x"], r["y"]] for r in result.rows if r["group"] == "fruit"])
    cars = np.array([[r["x"], r["y"]] for r in result.rows if r["group"] == "car"])
    within = np.linalg.norm(fruit - fruit.mean(0), axis=1).mean()
    assert np.linalg.norm(fruit.mean(0) - cars.mean(0)) > within
