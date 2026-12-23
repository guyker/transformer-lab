"""Identify the spoken language with Whisper's language-token probabilities.

Run: uv run python -m examples.audio.language_id speech.ogg --top-k 5
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper.tokenization_whisper import LANGUAGES

from core.audio import load_audio
from core.cli import run_single_cli
from core.device import pick_device
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "openai/whisper-tiny"

SAMPLING_RATE = 16_000
# Whisper hears one 30-second window at a time; language detection uses only the first one.
WINDOW_SECONDS = 30
DEFAULT_TOP_K = 5
MAX_TOP_K = 20


@lru_cache(maxsize=1)
def get_model():
    processor = WhisperProcessor.from_pretrained(MODEL_ID)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID).to(pick_device()).eval()
    return processor, model


def language_name(token: str) -> str:
    """Turn a language token such as ``<|he|>`` into a readable name such as ``Hebrew``."""
    code = token.strip("<|>")
    return LANGUAGES.get(code, code).title()


def analyze(
    audio_path: str,
    top_k: int = DEFAULT_TOP_K,
) -> ClassificationResult:
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Choose between 1 and {MAX_TOP_K} languages.")
    started = time.perf_counter()
    waveform = load_audio(audio_path, SAMPLING_RATE)[: WINDOW_SECONDS * SAMPLING_RATE]

    processor, model = get_model()
    # Pad (or cut) to 30 s and convert to an 80-band log-Mel spectrogram: (1, 80, 3000).
    features = processor.feature_extractor(
        waveform, sampling_rate=SAMPLING_RATE, return_tensors="pt"
    ).input_features.to(model.device)

    # A transcript always starts "<|startoftranscript|> <|xx|> <|transcribe|> ...", where xx is
    # a language code. So the decoder's very first prediction IS the language guess: give it
    # only the start token and read the next-token logits, one decoder step, no generation.
    start_token = processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    decoder_input_ids = torch.tensor([[start_token]], device=model.device)
    with torch.no_grad():
        logits = model(input_features=features, decoder_input_ids=decoder_input_ids).logits[0, -1]

    # The logits cover all ~51,865 vocabulary tokens. Keep only the 99 language tokens and
    # apply softmax over them, so the scores are a probability distribution over languages.
    lang_to_id = model.generation_config.lang_to_id
    tokens = list(lang_to_id)
    probabilities = torch.softmax(logits[list(lang_to_id.values())], dim=-1).cpu()
    best = torch.topk(probabilities, top_k)
    return ClassificationResult(
        "spoken language",
        MODEL_ID,
        str(model.device),
        time.perf_counter() - started,
        [
            Prediction(language_name(tokens[index]), float(score))
            for score, index in zip(best.values, best.indices, strict=True)
        ],
    )


if __name__ == "__main__":
    run_single_cli(analyze, "Identify the spoken language.", "audio", top_k=DEFAULT_TOP_K)
