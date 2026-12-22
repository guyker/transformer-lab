"""Readable, runnable usage examples.

Each module exposes an ``analyze`` function and runs independently of the UI.
"""

# The one place the genre model is chosen. Any Hugging Face audio-classification checkpoint
# that takes 16 kHz audio can be swapped in here.
GENRE_MODEL_ID = "sanchit-gandhi/distilhubert-finetuned-gtzan"
SENTIMENT_MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
SPEECH_COMMANDS_MODEL_ID = "superb/wav2vec2-base-superb-ks"
TRANSCRIPTION_MODEL_ID = "openai/whisper-tiny.en"
EMOTION_MODEL_ID = "j-hartmann/emotion-english-distilroberta-base"
TOPIC_MODEL_ID = "typeform/distilbert-base-uncased-mnli"
VIT_MODEL_ID = "google/vit-base-patch16-224"
RESNET_MODEL_ID = "microsoft/resnet-50"

# The model was fine-tuned on 30-second GTZAN clips, so we feed it ~30-second pieces.
CHUNK_SECONDS = 30.0

# Equal-length chunks are processed in small batches to limit memory use.
BATCH_SIZE = 2
MAX_AUDIO_BATCH_SIZE = 4
