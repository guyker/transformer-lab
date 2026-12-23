"""Answer a short question about an image with ViLT, fine-tuned on VQAv2.

Run: uv run python -m examples.vision_language.visual_qa photo.jpg "How many cats are there?"
"""

from __future__ import annotations

import time
from functools import lru_cache

import torch
from transformers import ViltForQuestionAnswering, ViltProcessor

from core.cli import run_single_cli
from core.device import pick_device
from core.image import load_rgb
from core.result import ClassificationResult, Prediction

# The Hugging Face Hub checkpoint this example downloads and runs.
MODEL_ID = "dandelin/vilt-b32-finetuned-vqa"

DEFAULT_TOP_K = 5
MAX_TOP_K = 20
# ViLT's text position embeddings stop at 40 tokens, so longer questions are cut off.
MAX_QUESTION_TOKENS = 40


@lru_cache(maxsize=1)
def load_model():
    device = pick_device()
    processor = ViltProcessor.from_pretrained(MODEL_ID)
    model = ViltForQuestionAnswering.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def analyze(image_path: str, question: str, top_k: int = DEFAULT_TOP_K) -> ClassificationResult:
    if not question.strip():
        raise ValueError("Enter a question about the image.")
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"Choose between 1 and {MAX_TOP_K} answers.")
    started = time.perf_counter()
    image = load_rgb(image_path)
    processor, model, device = load_model()

    # One input sequence holds both modalities: the question's word pieces followed by the
    # image's 32x32 patches. Every layer lets words attend to patches and patches to words.
    inputs = processor(
        images=image,
        text=question.strip(),
        return_tensors="pt",
        truncation=True,
        max_length=MAX_QUESTION_TOKENS,
    ).to(device)
    with torch.inference_mode():
        logits = model(**inputs).logits[0]
    # VQA is treated as classification over the ~3,100 most common answers in VQAv2, not as
    # free text generation. The model was trained with one sigmoid per answer (several human
    # answers can be right), so the scores are independent and need not add up to 100%.
    scores = torch.sigmoid(logits)
    best = torch.topk(scores, top_k)
    predictions = [
        Prediction(model.config.id2label[index], score)
        for score, index in zip(best.values.tolist(), best.indices.tolist(), strict=True)
    ]
    return ClassificationResult(
        "answer", MODEL_ID, device, time.perf_counter() - started, predictions
    )


if __name__ == "__main__":
    run_single_cli(
        analyze, "Answer a question about an image.", "image", "question", top_k=DEFAULT_TOP_K
    )
