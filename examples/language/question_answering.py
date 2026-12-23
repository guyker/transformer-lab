"""Find the answer to a question inside a passage with extractive question answering (DistilBERT).

Run: uv run python -m examples.language.question_answering "Paris is in France." "Where is Paris?"
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from core.cli import run_single_cli
from core.device import pick_device
from core.result import HighlightResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "distilbert/distilbert-base-cased-distilled-squad"

DEFAULT_MAX_ANSWER_TOKENS = 30
MAX_ANSWER_TOKENS = 100
# DistilBERT has 512 position embeddings; question + context must fit in one window.
MAX_INPUT_TOKENS = 512


@lru_cache(maxsize=1)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_ID).to(pick_device()).eval()
    return tokenizer, model


def best_span(
    start_probs: torch.Tensor, end_probs: torch.Tensor, allowed: torch.Tensor, max_tokens: int
) -> tuple[int, int, float]:
    """Return (start, end, score) maximising P(start) * P(end) over valid spans."""
    # Outer product: scores[i, j] = P(start = i) * P(end = j) for every pair of positions.
    scores = start_probs[:, None] * end_probs[None, :]
    # Keep only spans that end after they start, are short enough and lie inside the context.
    length = torch.arange(len(start_probs))
    valid = (length[None, :] >= length[:, None]) & (length[None, :] - length[:, None] < max_tokens)
    valid &= allowed[:, None] & allowed[None, :]
    scores = torch.where(valid, scores, torch.zeros_like(scores))
    flat = int(torch.argmax(scores))
    start, end = divmod(flat, scores.shape[1])
    return start, end, float(scores[start, end])


def analyze(
    context: str,
    question: str,
    max_answer_tokens: int = DEFAULT_MAX_ANSWER_TOKENS,
) -> HighlightResult:
    if not context.strip():
        raise ValueError("Enter a context passage that contains the answer.")
    if not question.strip():
        raise ValueError("Enter a question about the context.")
    if not 1 <= max_answer_tokens <= MAX_ANSWER_TOKENS:
        raise ValueError(f"Max answer tokens must be between 1 and {MAX_ANSWER_TOKENS}.")
    started = time.perf_counter()
    tokenizer, model = load_model()
    device = pick_device()

    # Question and context go in as one pair: [CLS] question [SEP] context [SEP].
    # Only the context is truncated, and offsets map each token back to its characters.
    encoded = tokenizer(
        question,
        context,
        truncation="only_second",
        max_length=MAX_INPUT_TOKENS,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets = encoded.pop("offset_mapping")[0]
    # sequence_ids marks which tokens belong to the context (1); the answer must come from there.
    allowed = torch.tensor([sequence == 1 for sequence in encoded.sequence_ids(0)])

    # The model does not write an answer: it scores every token twice, as a possible answer
    # start (start logits) and a possible answer end (end logits).
    with torch.no_grad():
        outputs = model(**encoded.to(device))
    start_probs = outputs.start_logits[0].softmax(-1).cpu()
    end_probs = outputs.end_logits[0].softmax(-1).cpu()
    start, end, score = best_span(start_probs, end_probs, allowed, max_answer_tokens)

    # Offsets turn the token span back into the exact characters of the original context.
    first, last = int(offsets[start][0]), int(offsets[end][1])
    answer = context[first:last]
    spans = [
        (context[:first], None),
        (answer, f"answer {score:.0%}"),
        (context[last:], None),
    ]
    spans = [(text, label) for text, label in spans if text]
    last_context_token = int(allowed.nonzero()[-1])
    note = f"Answer: {answer} (score {score:.1%})"
    if int(offsets[last_context_token][1]) < len(context.rstrip()):
        note += f"; context truncated to fit {MAX_INPUT_TOKENS} tokens"
    return HighlightResult(MODEL_ID, device, time.perf_counter() - started, spans, note)


if __name__ == "__main__":
    run_single_cli(
        analyze,
        "Extract an answer from a context passage.",
        "context",
        "question",
        max_answer_tokens=DEFAULT_MAX_ANSWER_TOKENS,
    )
