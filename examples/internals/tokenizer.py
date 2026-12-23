"""Split text into tokens with four different tokenizers and compare how they cut it.

Run: uv run python -m examples.internals.tokenizer "Isn't it magic?" --tokenizer "BERT (WordPiece)"
"""

from __future__ import annotations

import time
from functools import lru_cache

from transformers import AutoTokenizer

from core.cli import run_single_cli
from core.result import TableResult

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "openai-community/gpt2"
BERT_ID = "google-bert/bert-base-uncased"
QWEN_ID = "Qwen/Qwen2.5-0.5B"
T5_ID = "google-t5/t5-small"

# Only the tokenizer files (vocabulary and merge rules, a few MB) are downloaded, never weights.
TOKENIZERS = {
    "GPT-2 (BPE)": MODEL_ID,
    "BERT (WordPiece)": BERT_ID,
    "Qwen2.5 (byte-level BPE, 151k vocab)": QWEN_ID,
    "T5 (SentencePiece)": T5_ID,
}
DEFAULT_TOKENIZER = "GPT-2 (BPE)"
MAX_CHARACTERS = 5000


@lru_cache(maxsize=len(TOKENIZERS))
def load_tokenizer(model_id: str):
    return AutoTokenizer.from_pretrained(model_id)


def analyze(text: str, tokenizer: str = DEFAULT_TOKENIZER) -> TableResult:
    if not text.strip():
        raise ValueError("Enter text to tokenize.")
    if len(text) > MAX_CHARACTERS:
        raise ValueError(f"Use at most {MAX_CHARACTERS} characters.")
    if tokenizer not in TOKENIZERS:
        raise ValueError(f"Tokenizer must be one of: {', '.join(TOKENIZERS)}.")
    started = time.perf_counter()
    model_id = TOKENIZERS[tokenizer]
    tok = load_tokenizer(model_id)

    # add_special_tokens=True shows what the model really sees: BERT wraps text in [CLS] ... [SEP]
    # and T5 appends </s>; GPT-2 and Qwen add nothing. The offsets map every token back to the
    # characters it came from (special tokens cover no characters).
    encoding = tok(text, add_special_tokens=True, return_offsets_mapping=True)
    ids = encoding["input_ids"]
    # The raw token strings show each algorithm's markers: GPT-2/Qwen write a leading space as
    # "Ġ" (their byte-level alphabet), WordPiece marks a word continuation with "##", and
    # SentencePiece marks the start of a word with "▁". BERT-uncased also lowercases first.
    tokens = tok.convert_ids_to_tokens(ids)
    # <unk> is a special token too, but it stands for real characters the vocabulary lacks.
    special = set(tok.all_special_ids) - {tok.unk_token_id}
    rows = []
    for number, (token, token_id, (start, end)) in enumerate(
        zip(tokens, ids, encoding["offset_mapping"], strict=True), start=1
    ):
        piece = "(special)" if token_id in special else repr(text[start:end])
        rows.append([number, token, token_id, piece])

    content = sum(1 for token_id in ids if token_id not in special)
    return TableResult(
        model_id,
        "cpu",
        time.perf_counter() - started,
        ["#", "token", "id", "characters"],
        rows,
        summary=f"{len(ids)} tokens ({len(ids) - content} special) for {len(text)} characters: "
        f"{len(text) / max(content, 1):.2f} characters per token; vocabulary {len(tok):,}.",
    )


if __name__ == "__main__":
    run_single_cli(
        analyze, "Show how a tokenizer splits text.", "text", tokenizer=DEFAULT_TOKENIZER
    )
