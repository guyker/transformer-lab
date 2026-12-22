from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from core.audio import Chunk
from core.result import aggregate, build_result, top_k

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def chunk(start, end):
    return Chunk(np.zeros(1), start, end)


def test_aggregate_weights_by_segment_duration():
    chunks = [chunk(0, 30), chunk(30, 40)]
    probs = [{"rock": 1.0, "jazz": 0.0}, {"rock": 0.0, "jazz": 1.0}]
    assert aggregate(chunks, probs) == pytest.approx({"rock": 0.75, "jazz": 0.25})


def test_aggregate_requires_one_mapping_per_chunk():
    with pytest.raises(ValueError):
        aggregate([chunk(0, 1)], [])


def test_top_k_sorts_best_first_and_truncates():
    assert [p.label for p in top_k({"a": 0.1, "b": 0.7, "c": 0.2}, 2)] == ["b", "c"]


def test_build_result_fills_overall_and_segments():
    result = build_result(
        characteristic="genre",
        model_id="m",
        device="cpu",
        chunks=[chunk(0, 30), chunk(30, 60)],
        segment_probabilities=[{"rock": 0.9, "pop": 0.1}, {"rock": 0.3, "pop": 0.7}],
        top_k_count=1,
        elapsed_seconds=0.5,
    )
    assert result.top.label == "rock"
    assert result.top.score == pytest.approx(0.6)
    assert result.audio_seconds == 60
    assert [s.predictions[0].label for s in result.segments] == ["rock", "pop"]
    assert "rock" in result.to_text()


@pytest.mark.parametrize("path", sorted(EXAMPLES_DIR.glob("*.py")), ids=lambda p: p.name)
def test_examples_never_import_the_ui(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules = [
        name
        for node in ast.walk(tree)
        for name in (
            [a.name for a in node.names] if isinstance(node, ast.Import)
            else [node.module or ""] if isinstance(node, ast.ImportFrom)
            else []
        )
    ]  # fmt: skip
    assert not [m for m in modules if m.split(".")[0] in {"app", "gradio"}]
