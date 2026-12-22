"""Readable, runnable usage examples.

Each module exposes ``analyze(audio_path, top_k) -> AnalysisResult``.

Examples import only from ``core`` (never from ``app``), so each one can be read and run alone.
"""

# The one place the genre model is chosen. Any Hugging Face audio-classification checkpoint
# that takes 16 kHz audio can be swapped in here.
GENRE_MODEL_ID = "sanchit-gandhi/distilhubert-finetuned-gtzan"

# The model was fine-tuned on 30-second GTZAN clips, so we feed it ~30-second pieces.
CHUNK_SECONDS = 30.0
