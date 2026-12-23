"""Answer a question about a small table with TAPAS, which selects cells and an aggregation.

Run: uv run python -m examples.language.table_qa planets.csv "Which planet has the most moons?"
"""

from __future__ import annotations

import io
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd
import torch
from transformers import TapasForQuestionAnswering, TapasTokenizer

from core.cli import run_single_cli
from core.device import pick_device
from core.result import TextResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "google/tapas-base-finetuned-wtq"

# The table is flattened into tokens together with the question; BERT reads at most 512.
MAX_INPUT_TOKENS = 512


@lru_cache(maxsize=1)
def load_model():
    tokenizer = TapasTokenizer.from_pretrained(MODEL_ID)
    model = TapasForQuestionAnswering.from_pretrained(MODEL_ID).to(pick_device()).eval()
    return tokenizer, model


def to_frame(table: pd.DataFrame | str) -> pd.DataFrame:
    """Accept a DataFrame, CSV text or a .csv path; return a DataFrame of strings."""
    if isinstance(table, str):
        source = table.strip()
        if source.lower().endswith(".csv") and "\n" not in source:
            if not Path(source).is_file():
                raise ValueError(f"CSV file not found: {source}")
            source = Path(source).read_text(encoding="utf-8")
        table = pd.read_csv(io.StringIO(source), dtype=str, keep_default_na=False)
    frame = table.fillna("").astype(str)
    frame = frame[(frame != "").any(axis=1)].reset_index(drop=True)
    if frame.empty or len(frame.columns) == 0:
        raise ValueError("The table needs a header row and at least one row of values.")
    return frame


def number(cell: str) -> float | None:
    try:
        return float(cell.replace(",", "").strip())
    except ValueError:
        return None


def aggregate(operator: str, cells: list[str]) -> str:
    """Apply the predicted operator to the selected cells, as the WTQ task defines it."""
    if operator == "COUNT":
        return str(len(cells))
    values = [number(cell) for cell in cells]
    if operator in ("SUM", "AVERAGE") and cells and None not in values:
        total = sum(values)  # type: ignore[arg-type]
        result = total if operator == "SUM" else total / len(values)
        return f"{result:g}"
    return ", ".join(cells) or "(no cells selected)"


def analyze(table: pd.DataFrame | str, question: str) -> TextResult:
    if not question.strip():
        raise ValueError("Enter a question about the table.")
    frame = to_frame(table)
    started = time.perf_counter()
    tokenizer, model = load_model()
    device = pick_device()

    # TAPAS flattens the table row by row after the question. Besides word pieces it adds
    # extra token-type ids: column index, row index and numeric rank, so BERT knows where each
    # token sits in the table and how numbers compare. Rows that do not fit are dropped.
    inputs = tokenizer(
        table=frame,
        queries=[question],
        padding="max_length",
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
        return_tensors="pt",
    )
    # Two heads: one scores every token as "part of the answer" (cell selection), the other
    # classifies the question into an aggregation operator: NONE, SUM, AVERAGE or COUNT.
    with torch.no_grad():
        outputs = model(**inputs.to(device))
    # The tokenizer averages token scores per cell and keeps cells with probability > 0.5.
    coordinates, operator_ids = tokenizer.convert_logits_to_predictions(
        inputs.to("cpu"), outputs.logits.cpu(), outputs.logits_aggregation.cpu()
    )
    operator = model.config.aggregation_labels[int(operator_ids[0])]
    cells = [frame.iat[row, column] for row, column in coordinates[0]]

    answer = aggregate(operator, cells)
    lines = [answer, "", f"Aggregation: {operator}", f"Selected cells: {', '.join(cells) or '-'}"]
    return TextResult(
        MODEL_ID,
        device,
        time.perf_counter() - started,
        "\n".join(lines),
        f"{len(frame)} rows x {len(frame.columns)} columns",
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Answer a question about a CSV table with TAPAS.", "table", "question")
