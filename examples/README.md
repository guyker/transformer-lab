# Examples

Each file here is a self-contained, top-to-bottom readable example. They import only small
helpers from `core/` (audio loading, device choice, result format) and **never** the UI.

| # | File | Notebook | What it teaches |
|---|------|----------|-----------------|
| A | [`genre_pipeline.py`](genre_pipeline.py) | [`01_genre_pipeline.ipynb`](../notebooks/01_genre_pipeline.ipynb) | The shortest path: `pipeline("audio-classification")` |
| B | [`genre_step_by_step.py`](genre_step_by_step.py) | [`02_genre_step_by_step.ipynb`](../notebooks/02_genre_step_by_step.ipynb) | The same thing by hand: `AutoFeatureExtractor` → `AutoModelForAudioClassification` → logits → softmax → labels |
| C | [`text_sentiment.py`](text_sentiment.py) | — | English sentiment using DistilBERT and a configurable token limit |

For audio, read A, then B. Both use the model in
[`__init__.py`](__init__.py) (`GENRE_MODEL_ID`) and should give the same answer.

## Run

```powershell
uv run python -m examples.genre_pipeline     path\to\song.mp3 [--top-k 3] [--overlap-seconds 5]
uv run python -m examples.genre_step_by_step path\to\song.flac
uv run python -m examples.text_sentiment "I enjoyed this film." --max-length 64
```

## The contract

Audio examples expose:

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
The text example takes text and a `max_length` in tokens, and returns a `ClassificationResult`
without a segment timeline. The workbench's **View code** tab displays the registered module.
