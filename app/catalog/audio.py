"""Catalog entries for the Audio group."""

from __future__ import annotations

from app.spec import About, Analyzer, Input, Sample, Setting
from core.audio import MIN_OVERLAP_HOP_SECONDS
from examples.audio import (
    BATCH_SIZE,
    CHUNK_SECONDS,
    GENRE_MODEL_ID,
    MAX_AUDIO_BATCH_SIZE,
    genre_pipeline,
    genre_step_by_step,
    language_id,
    multilingual_transcription,
    sound_events,
    speech_commands,
    speech_emotion,
    speech_transcription,
    speech_translation,
    text_to_speech,
    timestamped_transcript,
    zero_shot,
)

AUDIO = Input("audio", "Audio")
SPEECH_SAMPLE = Sample(
    "LibriSpeech sentence",
    ("https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/1.flac",),
)
MLK_SAMPLE = Sample(
    "“I have a dream” (13 s)",
    ("https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac",),
)
HINDI_SAMPLE = Sample(
    "Hindi sentence",
    ("https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/hindi.ogg",),
)
WHISPER_PAPER = ("Whisper paper", "https://arxiv.org/abs/2212.04356")

GENRE_SETTINGS = (
    Setting("top_k", "Top-k labels", 5, "How many genre scores to show.", 1, 10),
    Setting(
        "overlap_seconds",
        "Chunk overlap (seconds)",
        0.0,
        "Audio repeated at each chunk boundary; smooths results for songs with sections.",
        0,
        CHUNK_SECONDS - MIN_OVERLAP_HOP_SECONDS,
        step=1,
        advanced=True,
    ),
    Setting(
        "batch_size",
        "Batch size",
        BATCH_SIZE,
        "Equal-length chunks per inference call. Larger batches use more memory, same result.",
        1,
        MAX_AUDIO_BATCH_SIZE,
        advanced=True,
    ),
)

GENRE_ABOUT = dict(
    task="audio-classification",
    architecture="DistilHuBERT: a CNN waveform encoder and 2 transformer layers, mean-pooled into "
    "a 10-way classification head.",
    parameters="24 M",
    download="~95 MB",
    license="Apache-2.0",
    limits="Any length. Audio is split into ~30 s chunks (the training clip length); each chunk "
    "is scored and the scores are averaged, weighted by chunk length.",
    limitations="GTZAN is small (1,000 clips) and dated: expect rough answers for modern music "
    "or genres outside the 10 classes.",
    tips=(
        "Compare a song's per-segment table: intros and outros often get different labels.",
        "Set an overlap of 10–15 s and watch how segment boundaries change the overall scores.",
    ),
    links=(
        ("GTZAN dataset", "https://huggingface.co/datasets/marsyas/gtzan"),
        ("HuBERT paper", "https://arxiv.org/abs/2106.07447"),
    ),
)

ANALYZERS = (
    Analyzer(
        "genre-pipeline",
        "Audio",
        "Music genre / Pipeline",
        "Predict ten GTZAN genres with the Hugging Face audio-classification pipeline.",
        genre_pipeline.analyze,
        (AUDIO,),
        GENRE_SETTINGS,
        "segments",
        (GENRE_MODEL_ID,),
        About(
            summary="Scores a song against ten genres (blues to rock) and shows which parts of "
            "the song sound like which genre.",
            demonstrates="The shortest path to a result: pipeline() bundles feature extraction, "
            "the model and softmax post-processing.",
            how=(
                "Decode the file to mono 16 kHz audio.",
                "Cut it into ~30 s chunks.",
                "Run the audio-classification pipeline on small batches of equal-length chunks.",
                "Average the per-chunk probabilities, weighted by duration, and keep the top-k.",
            ),
            **GENRE_ABOUT,
        ),
        output_label="Overall genre",
        keywords=("music", "gtzan", "hubert"),
    ),
    Analyzer(
        "genre-step-by-step",
        "Audio",
        "Music genre / Step by step",
        "The same model with an explicit feature extractor, forward pass and softmax.",
        genre_step_by_step.analyze,
        (AUDIO,),
        GENRE_SETTINGS,
        "segments",
        (GENRE_MODEL_ID,),
        About(
            summary="Gives the same answer as the pipeline example, but writes out every step.",
            demonstrates="What pipeline() hides: input normalisation, logits, softmax and the "
            "id2label mapping from class index to genre name.",
            how=(
                "Load AutoFeatureExtractor and AutoModelForAudioClassification.",
                "Normalise each chunk's waveform into input_values (batch, samples).",
                "Run the model to get logits (batch, 10).",
                "Apply softmax to turn logits into probabilities and map indices to genres.",
            ),
            **GENRE_ABOUT,
        ),
        output_label="Overall genre",
        keywords=("music", "gtzan", "logits", "softmax"),
    ),
    Analyzer(
        "speech-commands",
        "Audio",
        "Speech commands / Wav2Vec2",
        "Recognise one short spoken command such as yes, stop or go.",
        speech_commands.analyze,
        (AUDIO,),
        (
            Setting(
                "top_k",
                "Top-k labels",
                speech_commands.DEFAULT_TOP_K,
                "How many command scores to show.",
                1,
                speech_commands.MAX_TOP_K,
            ),
        ),
        "labels",
        (speech_commands.MODEL_ID,),
        About(
            task="audio-classification",
            summary="Picks which of 12 keywords was spoken: yes, no, up, down, left, right, on, "
            "off, stop, go, plus unknown and silence.",
            demonstrates="Keyword spotting: a speech model fine-tuned on a fixed vocabulary, "
            "rather than a general transcriber.",
            how=(
                "Decode the clip to 16 kHz mono and check it is at most 3 seconds.",
                "Run the audio-classification pipeline and keep the top-k commands.",
            ),
            architecture="Wav2Vec2 base: a CNN feature encoder and 12 transformer layers, "
            "fine-tuned on Speech Commands (SUPERB keyword spotting).",
            parameters="95 M",
            download="~380 MB",
            license="Apache-2.0",
            limits="One command, at most 3 seconds; training clips are 1 second long.",
            limitations="Any other word should score as _unknown_; accents and background noise "
            "reduce accuracy.",
            tips=("Record yourself saying “stop”, then a word outside the list.",),
            links=(("SUPERB benchmark", "https://superbbenchmark.org/"),),
        ),
        output_label="Command",
        keywords=("keyword spotting", "wav2vec2"),
    ),
    Analyzer(
        "speech-transcription",
        "Audio",
        "Speech transcription / Whisper",
        "Transcribe an English speech clip up to 30 seconds.",
        speech_transcription.analyze,
        (AUDIO,),
        (
            Setting(
                "max_new_tokens",
                "Output token limit",
                speech_transcription.DEFAULT_MAX_NEW_TOKENS,
                "Upper bound on generated tokens; lower values can cut off the transcript.",
                1,
                speech_transcription.MAX_NEW_TOKENS,
            ),
        ),
        "text",
        (speech_transcription.MODEL_ID,),
        About(
            task="automatic-speech-recognition",
            summary="Writes down what was said in an English recording.",
            demonstrates="Sequence-to-sequence generation: an encoder reads the sound, a decoder "
            "writes text one token at a time.",
            how=(
                "Decode the clip to 16 kHz mono and check it is at most 30 seconds.",
                "Convert the waveform to a log-Mel spectrogram.",
                "Generate text tokens with the decoder until it stops or hits the limit.",
            ),
            architecture="Whisper tiny.en: a 4-layer transformer encoder-decoder over 80-channel "
            "log-Mel spectrograms.",
            parameters="39 M",
            download="~150 MB",
            license="Apache-2.0",
            limits="English only, at most 30 seconds (one Whisper window).",
            limitations="Tiny is the smallest Whisper: it mishears names and noisy speech, and "
            "may hallucinate text for music or silence.",
            tips=("Try the LibriSpeech sample, then a recording of your own voice.",),
            links=(("Whisper paper", "https://arxiv.org/abs/2212.04356"),),
        ),
        samples=(SPEECH_SAMPLE,),
        output_label="Transcript",
        keywords=("asr", "speech to text", "whisper"),
    ),
    Analyzer(
        "audio-sound-events",
        "Audio",
        "Sound events / AST",
        "Tag the sounds in a recording with the 527 AudioSet classes, several at once.",
        sound_events.analyze,
        (AUDIO,),
        (
            Setting(
                "top_k",
                "Top-k labels",
                sound_events.DEFAULT_TOP_K,
                "How many sound labels to show.",
                1,
                sound_events.MAX_TOP_K,
            ),
            Setting(
                "max_seconds",
                "Seconds to analyze",
                sound_events.DEFAULT_MAX_SECONDS,
                "Only the start of the recording is analyzed, in 10-second windows.",
                10,
                sound_events.MAX_SECONDS,
                step=10,
                advanced=True,
            ),
        ),
        "labels",
        (sound_events.MODEL_ID,),
        About(
            task="audio-classification",
            summary="Lists the sounds it hears, such as speech, music, a dog, a siren or "
            "applause, each with its own independent score.",
            demonstrates="Multi-label classification: sigmoid scores every class on its own, so "
            "several sounds can be present at once, unlike softmax which makes them compete.",
            how=(
                "Decode the file to 16 kHz mono and keep the first N seconds.",
                "Cut it into 10-second windows (AST's training clip length).",
                "Turn each window into a 128-band log-Mel spectrogram of 1024 frames.",
                "Run AST, apply sigmoid to the 527 logits, keep each class's highest score "
                "over all windows, and show the top-k.",
            ),
            architecture="Audio Spectrogram Transformer: a ViT-style encoder (12 layers) over "
            "16x16 spectrogram patches, fine-tuned on AudioSet.",
            parameters="87 M",
            download="~330 MB",
            license="BSD-3-Clause",
            limits="Analyzes at most the first 120 s (30 s by default) in 10-second windows; "
            "windows under 1 s at the end are skipped.",
            limitations="AudioSet labels come from YouTube clips and are noisy; rare classes "
            "score poorly, and quiet background sounds are often missed next to speech or music.",
            tips=(
                "Try a street or kitchen recording: several labels should score high together.",
                "Note that the scores do not add up to 100 %; each is an independent yes/no.",
            ),
            links=(
                ("AST paper", "https://arxiv.org/abs/2104.01778"),
                ("AudioSet ontology", "https://research.google.com/audioset/ontology/index.html"),
            ),
        ),
        samples=(SPEECH_SAMPLE, MLK_SAMPLE),
        output_label="Sounds",
        keywords=("audioset", "ast", "sound event detection", "multi-label", "sigmoid"),
    ),
    Analyzer(
        "audio-speech-emotion",
        "Audio",
        "Speech emotion / Wav2Vec2",
        "Recognise whether a speaker sounds neutral, happy, angry or sad.",
        speech_emotion.analyze,
        (AUDIO,),
        (
            Setting(
                "top_k",
                "Top-k labels",
                speech_emotion.DEFAULT_TOP_K,
                "How many emotion scores to show.",
                1,
                speech_emotion.MAX_TOP_K,
            ),
        ),
        "labels",
        (speech_emotion.MODEL_ID,),
        About(
            task="audio-classification",
            summary="Scores one spoken utterance against four emotions: neutral, happy, angry "
            "and sad.",
            demonstrates="Reusing a self-supervised speech encoder for paralinguistics: the "
            "model hears tone of voice, not the words.",
            how=(
                "Decode the clip to 16 kHz mono and check it is at most 30 seconds.",
                "Pack the raw waveform into input_values with the feature extractor.",
                "Run Wav2Vec2; its head mean-pools the frames into 4 logits.",
                "Apply softmax and map the IEMOCAP codes (neu, hap, ang, sad) to names.",
            ),
            architecture="Wav2Vec2 base: a CNN feature encoder and 12 transformer layers, "
            "fine-tuned on IEMOCAP (SUPERB emotion recognition).",
            parameters="95 M",
            download="~360 MB",
            license="Apache-2.0",
            limits="One utterance, at most 30 seconds; the training utterances are a few "
            "seconds long, and longer clips blur several emotions into one score.",
            limitations="IEMOCAP is ten actors performing in English; spontaneous, accented or "
            "noisy speech is much harder, and only four emotions exist.",
            tips=(
                "Say the same sentence calmly and then angrily and compare the scores.",
                "Compare the MLK sample with the LibriSpeech reading.",
            ),
            links=(
                ("SUPERB benchmark", "https://superbbenchmark.org/"),
                ("wav2vec 2.0 paper", "https://arxiv.org/abs/2006.11477"),
            ),
        ),
        samples=(SPEECH_SAMPLE, MLK_SAMPLE),
        output_label="Emotion",
        keywords=("emotion recognition", "iemocap", "superb", "wav2vec2", "paralinguistics"),
    ),
    Analyzer(
        "audio-multilingual-transcription",
        "Audio",
        "Multilingual transcription / Whisper",
        "Transcribe speech in about 100 languages, detecting the language or forcing one.",
        multilingual_transcription.analyze,
        (AUDIO,),
        (
            Setting(
                "language",
                "Language",
                multilingual_transcription.DEFAULT_LANGUAGE,
                "auto lets Whisper detect the language; otherwise its language token is forced.",
                choices=multilingual_transcription.LANGUAGES,
            ),
        ),
        "text",
        (multilingual_transcription.MODEL_ID,),
        About(
            task="automatic-speech-recognition",
            summary="Writes down what was said in the language it was said in, and reports the "
            "detected (or forced) language.",
            demonstrates="Prompting with special tokens: the same decoder handles every "
            "language because <|language|> and <|transcribe|> tokens start the output.",
            how=(
                "Decode the clip to 16 kHz mono (at most 10 minutes).",
                "Build the decoder prompt: start token, language token (predicted when auto), "
                "<|transcribe|>.",
                "Generate text with timestamps, which lets Whisper move through 30-second "
                "windows one after another.",
                "Join the text and report the language tokens it used.",
            ),
            architecture="Whisper tiny: a 4-layer transformer encoder-decoder over 80-channel "
            "log-Mel spectrograms, trained on 680,000 hours of multilingual speech.",
            parameters="39 M",
            download="~150 MB",
            license="Apache-2.0",
            limits="At most 10 minutes; audio over 30 seconds is transcribed window by window. "
            "Language detection uses the first 30 seconds.",
            limitations="Tiny is weak outside English: it may romanise or mishear words, "
            "confuse similar languages, and hallucinate text on music or silence.",
            tips=(
                "Transcribe the Hindi sample with auto, then force hebrew to see what a wrong "
                "language token does.",
                "Compare with the timestamped transcript example on the same English clip.",
            ),
            links=(WHISPER_PAPER,),
        ),
        samples=(HINDI_SAMPLE, SPEECH_SAMPLE),
        output_label="Transcript",
        keywords=("asr", "speech to text", "whisper", "multilingual", "language"),
    ),
    Analyzer(
        "audio-speech-translation",
        "Audio",
        "Speech translation / Whisper",
        "Translate speech in another language straight into English text.",
        speech_translation.analyze,
        (AUDIO,),
        (
            Setting(
                "source_language",
                "Source language",
                speech_translation.DEFAULT_SOURCE_LANGUAGE,
                "The spoken language; auto lets Whisper detect it.",
                choices=speech_translation.SOURCE_LANGUAGES,
            ),
        ),
        "text",
        (speech_translation.MODEL_ID,),
        About(
            task="automatic-speech-recognition",
            summary="Listens to speech in any of Whisper's languages and writes an English "
            "translation, without a separate transcription step.",
            demonstrates="Multitask prompting: swapping one task token (<|translate|> instead "
            "of <|transcribe|>) changes what the same model does.",
            how=(
                "Decode the clip to 16 kHz mono (at most 10 minutes).",
                "Build the decoder prompt: start token, source language token, <|translate|>.",
                "Generate English text with timestamps, window by window.",
            ),
            architecture="Whisper tiny: a 4-layer transformer encoder-decoder over 80-channel "
            "log-Mel spectrograms.",
            parameters="39 M",
            download="~150 MB",
            license="Apache-2.0",
            limits="At most 10 minutes, translated in 30-second windows. English is the only "
            "target language.",
            limitations="Tiny translates loosely and often gets details wrong; larger Whisper "
            "models translate far better. English input is simply transcribed.",
            tips=("Translate the Hindi sample, then transcribe it with the multilingual example.",),
            links=(WHISPER_PAPER,),
        ),
        samples=(HINDI_SAMPLE,),
        output_label="English translation",
        keywords=("speech translation", "whisper", "translate", "multilingual"),
    ),
    Analyzer(
        "audio-timestamped-transcript",
        "Audio",
        "Timestamped transcript / Whisper",
        "Transcribe English speech into lines with start and end times.",
        timestamped_transcript.analyze,
        (AUDIO,),
        (),
        "table",
        (timestamped_transcript.MODEL_ID,),
        About(
            task="automatic-speech-recognition",
            summary="Turns an English recording into a subtitle-like table: one row per phrase "
            "with its start and end time in seconds.",
            demonstrates="Timestamp tokens: Whisper writes times as ordinary vocabulary tokens "
            "(<|0.00|> to <|30.00|>) between phrases.",
            how=(
                "Decode the clip to 16 kHz mono (at most 10 minutes).",
                "Generate tokens with return_timestamps=True, window by window.",
                "Pair the timestamp tokens around each phrase into (start, end) seconds.",
                "Skip empty phrases and fill a missing final end time with the audio length.",
            ),
            architecture="Whisper tiny.en: a 4-layer transformer encoder-decoder over 80-channel "
            "log-Mel spectrograms, English only.",
            parameters="39 M",
            download="~150 MB",
            license="Apache-2.0",
            limits="English only, at most 10 minutes; times are predicted in 0.02 s steps.",
            limitations="Phrase boundaries are approximate (often off by a few hundred "
            "milliseconds) and tiny may merge or split sentences oddly.",
            tips=("Play the clip and check where each line starts.",),
            links=(WHISPER_PAPER,),
        ),
        samples=(MLK_SAMPLE, SPEECH_SAMPLE),
        output_label="Transcript",
        keywords=("timestamps", "subtitles", "whisper", "asr"),
    ),
    Analyzer(
        "audio-language-id",
        "Audio",
        "Spoken language / Whisper",
        "Identify the spoken language from Whisper's language-token probabilities.",
        language_id.analyze,
        (AUDIO,),
        (
            Setting(
                "top_k",
                "Top-k languages",
                language_id.DEFAULT_TOP_K,
                "How many languages to show.",
                1,
                language_id.MAX_TOP_K,
            ),
        ),
        "labels",
        (language_id.MODEL_ID,),
        About(
            task="audio-classification",
            summary="Ranks Whisper's 99 languages by how likely each is to be the language "
            "spoken in the first 30 seconds.",
            demonstrates="How Whisper detects language: one decoder step after "
            "<|startoftranscript|>, reading the logits of the language tokens only.",
            how=(
                "Decode the clip to 16 kHz mono and keep the first 30 seconds.",
                "Convert it to an 80-channel log-Mel spectrogram and run the encoder.",
                "Run the decoder once on <|startoftranscript|> to get next-token logits.",
                "Keep the 99 language-token logits, apply softmax, and map codes to names.",
            ),
            architecture="Whisper tiny: a 4-layer transformer encoder-decoder over 80-channel "
            "log-Mel spectrograms.",
            parameters="39 M",
            download="~150 MB",
            license="Apache-2.0",
            limits="Only the first 30 seconds are used; a few seconds of clear speech is enough.",
            limitations="Closely related languages (Hindi/Urdu, Spanish/Galician, Norwegian "
            "variants) share probability; tiny is less certain than larger Whisper models.",
            tips=("The Hindi sample splits between Hindi and Urdu, which sound nearly identical.",),
            links=(WHISPER_PAPER,),
        ),
        samples=(HINDI_SAMPLE, SPEECH_SAMPLE),
        output_label="Language",
        keywords=("language identification", "lid", "whisper", "special tokens", "logits"),
    ),
    Analyzer(
        "audio-zero-shot",
        "Audio",
        "Zero-shot sounds / CLAP",
        "Match a recording against any sound labels you type, with no training.",
        zero_shot.analyze,
        (AUDIO,),
        (
            Setting(
                "labels",
                "Candidate labels",
                zero_shot.DEFAULT_LABELS,
                f"Comma-separated, 2 to {zero_shot.MAX_LABELS}; each becomes "
                "“This is a sound of <label>.”",
            ),
        ),
        "labels",
        (zero_shot.MODEL_ID,),
        About(
            task="zero-shot-audio-classification",
            summary="Scores a recording against labels you choose, such as dog barking or rain, "
            "by comparing it with a text description of each.",
            demonstrates="Contrastive audio-text embeddings: audio and captions are mapped into "
            "one space where matching pairs are close (the audio version of CLIP).",
            how=(
                "Decode the file to 48 kHz mono and keep the first 60 seconds.",
                "Cut it into 10-second windows and turn each label into a sentence prompt.",
                "Embed each window and every prompt; logits are scaled cosine similarities.",
                "Apply softmax over the labels per window, then average weighted by length.",
            ),
            architecture="CLAP: an HTSAT audio transformer and a RoBERTa text encoder, projected "
            "into a shared 512-dimensional embedding space.",
            parameters="153 M",
            download="~590 MB",
            license="Apache-2.0",
            limits="Analyzes the first 60 seconds in 10-second windows; 2 to 20 labels.",
            limitations="Scores only compare the labels you give: the best of bad options still "
            "wins. Wording matters, and unusual or very specific sounds are weak.",
            tips=(
                "Add a label that does not fit, then a near-synonym of the winner, and watch "
                "the scores shift.",
                "Try “man speaking, woman speaking” on the speech samples.",
            ),
            links=(
                ("CLAP paper", "https://arxiv.org/abs/2211.06687"),
                (
                    "Transformers CLAP docs",
                    "https://huggingface.co/docs/transformers/model_doc/clap",
                ),
            ),
        ),
        samples=(SPEECH_SAMPLE, MLK_SAMPLE),
        output_label="Best match",
        keywords=("clap", "zero-shot", "contrastive", "embeddings", "sound classification"),
    ),
    Analyzer(
        "audio-text-to-speech",
        "Audio",
        "Text to speech / MMS VITS",
        "Speak English text aloud with an end-to-end VITS voice.",
        text_to_speech.analyze,
        (Input("text", "Text", placeholder="Type English text to speak.", lines=3),),
        (
            Setting(
                "speaking_rate",
                "Speaking rate",
                text_to_speech.DEFAULT_SPEAKING_RATE,
                "Above 1 speaks faster, below 1 slower.",
                text_to_speech.MIN_SPEAKING_RATE,
                text_to_speech.MAX_SPEAKING_RATE,
                step=0.1,
            ),
            Setting(
                "seed",
                "Random seed",
                text_to_speech.DEFAULT_SEED,
                "VITS samples durations and voice variation from noise; the seed makes it "
                "repeatable.",
                0,
                text_to_speech.MAX_SEED,
                advanced=True,
            ),
        ),
        "audio",
        (text_to_speech.MODEL_ID,),
        About(
            task="text-to-speech",
            summary="Turns a sentence of English text into a 16 kHz speech waveform.",
            demonstrates="End-to-end speech synthesis: one model goes from characters to a "
            "waveform, with no separate spectrogram or vocoder step.",
            how=(
                "Tokenize the text into characters.",
                "Encode the characters and sample how long each one lasts, divided by the "
                "speaking rate.",
                "Expand to frames, transform with a normalising flow and decode with a "
                "HiFi-GAN generator to a waveform.",
            ),
            architecture="VITS: a transformer text encoder, stochastic duration predictor, "
            "normalising flow and HiFi-GAN decoder, trained for English in Meta's MMS project.",
            parameters="36 M",
            download="~140 MB",
            license="CC-BY-NC-4.0 (non-commercial use only)",
            limits=f"At most {text_to_speech.MAX_CHARACTERS} characters; digits and most symbols "
            "are dropped, so spell numbers out.",
            limitations="One voice with flat prosody; names, abbreviations and numbers are "
            "mispronounced or skipped.",
            tips=(
                "Change the seed to hear the same text with slightly different timing.",
                "Try speaking rates of 0.7 and 1.5.",
            ),
            links=(
                ("VITS paper", "https://arxiv.org/abs/2106.06103"),
                ("MMS paper", "https://arxiv.org/abs/2305.13516"),
            ),
        ),
        samples=(
            Sample("Greeting", ("Hello! Welcome to the transformer lab.",)),
            Sample(
                "Longer sentence",
                (
                    "Speech synthesis turns written words into sound. This voice was trained "
                    "as part of a project covering more than one thousand languages.",
                ),
            ),
        ),
        output_label="Speech",
        keywords=("tts", "speech synthesis", "vits", "mms", "text to speech"),
    ),
)
