"""Audio examples: music genre, speech commands, transcription, sound events and speech synthesis.

The constants below are shared by the two music genre examples, which must stay in agreement.
"""

# Any Hugging Face audio-classification checkpoint that takes 16 kHz audio can be swapped in here.
GENRE_MODEL_ID = "sanchit-gandhi/distilhubert-finetuned-gtzan"

# The genre model was fine-tuned on 30-second GTZAN clips, so we feed it ~30-second pieces.
CHUNK_SECONDS = 30.0

# Equal-length chunks are processed in small batches to limit memory use (never padded: K-001).
BATCH_SIZE = 2
MAX_AUDIO_BATCH_SIZE = 4
