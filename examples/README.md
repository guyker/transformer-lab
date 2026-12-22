# Examples

Each file here is a self-contained, top-to-bottom readable example. They import only small
helpers from `core/` (audio loading, device choice, result format) and **never** the UI.

| # | File | Notebook | What it teaches |
|---|------|----------|-----------------|
| A | [`genre_pipeline.py`](genre_pipeline.py) | [`01_genre_pipeline.ipynb`](../notebooks/01_genre_pipeline.ipynb) | The shortest path: `pipeline("audio-classification")` |
| B | [`genre_step_by_step.py`](genre_step_by_step.py) | [`02_genre_step_by_step.ipynb`](../notebooks/02_genre_step_by_step.ipynb) | The same thing by hand: `AutoFeatureExtractor` → `AutoModelForAudioClassification` → logits → softmax → labels |

Suggested reading order: A, then B. Both use the model in
[`__init__.py`](__init__.py) (`GENRE_MODEL_ID`) and should give the same answer.

## Run

```powershell
uv run python -m examples.genre_pipeline     path\to\song.mp3 [more files...] [--top-k 3]
uv run python -m examples.genre_step_by_step path\to\song.flac
```

## The contract

Every example module exposes:

```python
def analyze(audio_path: str, top_k: int = 5) -> core.result.AnalysisResult
```

`AnalysisResult` holds the characteristic name, model id, device, overall top-k predictions
and per-segment (≈30 s) predictions. The CLI (`core/cli.py`) and the Gradio UI render it
generically, so they work for any new example without changes.
