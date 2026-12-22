# Examples

Each file here is a self-contained, top-to-bottom readable example. They import only small
helpers from `core/` (audio loading, device choice, result format) and **never** the UI.

| # | File | Notebook | What it teaches |
|---|------|----------|-----------------|
| A | [`genre_pipeline.py`](genre_pipeline.py) | [`01_genre_pipeline.ipynb`](../notebooks/01_genre_pipeline.ipynb) | The shortest path: `pipeline("audio-classification")` |
| B | [`genre_step_by_step.py`](genre_step_by_step.py) | [`02_genre_step_by_step.ipynb`](../notebooks/02_genre_step_by_step.ipynb) | The same thing by hand: `AutoFeatureExtractor` → `AutoModelForAudioClassification` → logits → softmax → labels |
| C | [`text_sentiment.py`](text_sentiment.py) | — | English sentiment using DistilBERT and a configurable token limit |
| D | [`speech_commands.py`](speech_commands.py) | — | Recognize one short spoken command with Wav2Vec2 (up to 3 seconds) |
| E | [`speech_transcription.py`](speech_transcription.py) | — | Generate an English transcript with Whisper Tiny (up to 30 seconds) |
| F | [`text_emotion.py`](text_emotion.py) | — | Score seven emotions with DistilRoBERTa |
| G | [`text_topic.py`](text_topic.py) | — | Rank five candidate topics with a zero-shot DistilBERT pipeline |
| H | [`image_vit.py`](image_vit.py) | — | Predict ImageNet labels using a Vision Transformer pipeline |
| I | [`image_resnet.py`](image_resnet.py) | — | Compare ViT with a convolutional baseline and see preprocessing, logits, and softmax explicitly |

For audio, read A, then B. Both use the model in
[`__init__.py`](__init__.py) (`GENRE_MODEL_ID`) and should give the same answer.

## Run

```powershell
uv run python -m examples.genre_pipeline     path\to\song.mp3 [--top-k 3] [--overlap-seconds 5]
uv run python -m examples.genre_step_by_step path\to\song.flac
uv run python -m examples.text_sentiment "I enjoyed this film." --max-length 64
uv run python -m examples.speech_commands command.wav --top-k 3
uv run python -m examples.speech_transcription speech.wav --max-new-tokens 192
uv run python -m examples.text_emotion "I can't wait!"
uv run python -m examples.text_topic "The team won the final."
uv run python -m examples.image_vit photo.jpg --top-k 3
uv run python -m examples.image_resnet photo.jpg --top-k 3
```

## The contract

The music genre examples expose:

```python
def analyze(
    audio_path: str,
    top_k: int = 5,
    *,
    overlap_seconds: float = 0.0,
    batch_size: int = 2,
    progress: Callable[[int, int], None] | None = None,
) -> core.result.AnalysisResult
```

`AnalysisResult` holds the characteristic name, model id, device, overall top-k predictions
and per-segment (≈30 s) predictions. The optional progress callback receives completed and
total chunk counts. The CLI (`core/cli.py`) and the Gradio UI render results generically.
Text, speech commands, and image classification return `ClassificationResult` with overall
scores only. Whisper returns `TranscriptResult`, not label probabilities. The workbench's
**View code** tab displays the actual registered module, including its teaching comments.
