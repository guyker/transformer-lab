"""Tests for the added Audio examples: fast validation checks, plus slow real-model runs.

The slow tests synthesise speech with the text-to-speech example and feed it to the other
examples, so no audio file is downloaded or committed.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from examples.audio import (
    language_id,
    multilingual_transcription,
    sound_events,
    speech_emotion,
    speech_translation,
    text_to_speech,
    timestamped_transcript,
    zero_shot,
)


def test_zero_shot_labels_are_split_deduplicated_and_bounded():
    assert zero_shot.parse_labels(" dog , rain,, dog,music ") == ["dog", "rain", "music"]
    with pytest.raises(ValueError, match="at least two"):
        zero_shot.parse_labels("dog, dog, ")
    with pytest.raises(ValueError, match="at most"):
        zero_shot.parse_labels(",".join(f"label {i}" for i in range(zero_shot.MAX_LABELS + 1)))


def test_language_tokens_become_readable_names():
    assert language_id.language_name("<|he|>") == "Hebrew"
    assert language_id.language_name("<|en|>") == "English"


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda path: sound_events.analyze(path, top_k=0), "sound labels"),
        (lambda path: sound_events.analyze(path, max_seconds=5), "Seconds to analyze"),
        (lambda path: speech_emotion.analyze(path, top_k=5), "emotion labels"),
        (lambda path: language_id.analyze(path, top_k=0), "languages"),
        (lambda path: multilingual_transcription.analyze(path, "klingon"), "Language must"),
        (lambda path: speech_translation.analyze(path, "klingon"), "Source language must"),
        (lambda path: zero_shot.analyze(path, "only one"), "at least two"),
    ],
)
def test_invalid_settings_are_rejected_before_loading_a_model(call, message):
    with pytest.raises(ValueError, match=message):
        call("unused.wav")


def test_speech_emotion_rejects_long_recordings(make_audio_file):
    path = make_audio_file(".wav", seconds=speech_emotion.MAX_SECONDS + 1)
    with pytest.raises(ValueError, match="at most"):
        speech_emotion.analyze(str(path))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"text": "   "}, "Enter text"),
        ({"text": "a" * (text_to_speech.MAX_CHARACTERS + 1)}, "at most"),
        ({"text": "hello", "speaking_rate": 3.0}, "Speaking rate"),
        ({"text": "hello", "seed": -1}, "Seed"),
    ],
)
def test_text_to_speech_validates_its_input(kwargs, message):
    with pytest.raises(ValueError, match=message):
        text_to_speech.analyze(**kwargs)


SENTENCE = "The weather is lovely today, so we are going for a long walk in the park."


@pytest.fixture(scope="module")
def speech_file(tmp_path_factory):
    result = text_to_speech.analyze(SENTENCE, seed=1)
    path = tmp_path_factory.mktemp("speech") / "speech.wav"
    sf.write(path, result.waveform, result.sampling_rate)
    return str(path)


@pytest.mark.slow
def test_text_to_speech_is_reproducible_and_rate_changes_length():
    first = text_to_speech.analyze("Testing one two three.", seed=3)
    again = text_to_speech.analyze("Testing one two three.", seed=3)
    faster = text_to_speech.analyze("Testing one two three.", 2.0, seed=3)
    assert first.sampling_rate == 16_000
    assert np.array_equal(first.waveform, again.waveform)
    assert len(faster.waveform) < 0.8 * len(first.waveform)
    assert np.abs(first.waveform).max() <= 1.0


@pytest.mark.slow
def test_sound_events_hear_speech_with_independent_scores(speech_file):
    result = sound_events.analyze(speech_file, top_k=sound_events.MAX_TOP_K)
    assert "Speech" in [p.label for p in result.overall[:3]]
    assert sum(p.score for p in result.overall) > 1  # sigmoid scores do not sum to one


@pytest.mark.slow
def test_speech_emotion_scores_four_emotions(speech_file):
    result = speech_emotion.analyze(speech_file)
    assert {p.label for p in result.overall} == {"neutral", "happy", "angry", "sad"}
    assert sum(p.score for p in result.overall) == pytest.approx(1, abs=1e-4)


@pytest.mark.slow
def test_multilingual_transcription_detects_english(speech_file):
    result = multilingual_transcription.analyze(speech_file)
    assert "walk" in result.text.lower()
    assert result.summary == "Detected language: english"


@pytest.mark.slow
def test_speech_translation_writes_english(speech_file):
    result = speech_translation.analyze(speech_file, "english")
    assert "park" in result.text.lower()


@pytest.mark.slow
def test_timestamped_transcript_rows_are_ordered(speech_file):
    result = timestamped_transcript.analyze(speech_file)
    assert result.headers == ["start (s)", "end (s)", "text"]
    assert result.rows and "walk" in " ".join(row[2] for row in result.rows).lower()
    assert all(start <= end for start, end, _ in result.rows)


@pytest.mark.slow
def test_language_id_ranks_english_first(speech_file):
    result = language_id.analyze(speech_file, top_k=3)
    assert result.top.label == "English"
    assert len(result.overall) == 3


@pytest.mark.slow
def test_zero_shot_prefers_speech(speech_file):
    result = zero_shot.analyze(speech_file, "speech, dog barking, rain")
    assert result.top.label == "speech"
