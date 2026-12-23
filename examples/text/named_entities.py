"""Find people, organisations, places and other names in English text with BERT NER.

Run: uv run python -m examples.text.named_entities "Ada Lovelace met Charles Babbage in London."
"""

from __future__ import annotations

import time
from collections import Counter
from functools import lru_cache

from transformers import pipeline

from core.cli import run_single_cli
from core.device import pick_device
from core.result import HighlightResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "dslim/bert-base-NER"

# CoNLL-2003 entity types predicted by this model.
ENTITY_NAMES = {"PER": "person", "ORG": "organisation", "LOC": "location", "MISC": "misc"}
DEFAULT_MIN_SCORE = 0.5


@lru_cache(maxsize=1)
def get_tagger():
    # aggregation_strategy="simple" merges word pieces and B-/I- tags back into whole entities:
    # the model itself labels every token ("B-PER" = beginning of a person, "I-PER" = inside).
    return pipeline(
        "token-classification",
        model=MODEL_ID,
        aggregation_strategy="simple",
        device=pick_device(),
    )


def analyze(text: str, min_score: float = DEFAULT_MIN_SCORE) -> HighlightResult:
    if not text.strip():
        raise ValueError("Enter text to tag.")
    if not 0.0 <= min_score <= 1.0:
        raise ValueError("Minimum confidence must be between 0 and 1.")
    started = time.perf_counter()
    tagger = get_tagger()
    # This is token classification: one label per token, not one per sentence. The model is
    # cased, so "Apple" and "apple" look different to it - capitalisation is a strong clue.
    entities = [entity for entity in tagger(text) if entity["score"] >= min_score]
    # Rebuild the text as (span, label) pieces using the character offsets the pipeline returns;
    # unlabelled text between entities gets None so the UI shows it plain.
    spans: list[tuple[str, str | None]] = []
    position = 0
    for entity in entities:
        if entity["start"] > position:
            spans.append((text[position : entity["start"]], None))
        group = entity["entity_group"]
        spans.append((text[entity["start"] : entity["end"]], ENTITY_NAMES.get(group, group)))
        position = entity["end"]
    if position < len(text):
        spans.append((text[position:], None))
    counts = Counter(label for _, label in spans if label)
    summary = ", ".join(f"{count} {label}" for label, count in counts.most_common()) or (
        "No entities found."
    )
    return HighlightResult(
        MODEL_ID, str(tagger.device), time.perf_counter() - started, spans, summary
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Find named entities.", "text", min_score=DEFAULT_MIN_SCORE)
