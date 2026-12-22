"""Readable, runnable usage examples.

Each module exposes ``analyze(audio_path, top_k, *, overlap_seconds, progress) -> AnalysisResult``.
The optional progress callback receives the number of completed and total chunks.

Examples import only from ``core`` (never from ``app``), so each one can be read and run alone.
"""

# The one place the genre model is chosen. Any Hugging Face audio-classification checkpoint
# that takes 16 kHz audio can be swapped in here.
GENRE_MODEL_ID = "sanchit-gandhi/distilhubert-finetuned-gtzan"
SENTIMENT_MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

# The model was fine-tuned on 30-second GTZAN clips, so we feed it ~30-second pieces.
CHUNK_SECONDS = 30.0

# Equal-length chunks are processed in small batches to limit memory use.
BATCH_SIZE = 2
MAX_AUDIO_BATCH_SIZE = 4
