# transformer-lab

Learning / showcase project: give it an audio file (WAV, FLAC or MP3) and get music
characteristics back using Hugging Face Transformers. The first characteristic is
**genre** (the 10 GTZAN classes: blues, classical, country, disco, hiphop, jazz, metal, pop,
reggae, rock), using [`sanchit-gandhi/distilhubert-finetuned-gtzan`](https://huggingface.co/sanchit-gandhi/distilhubert-finetuned-gtzan).

The **examples are the point**: small, commented files you can read top to bottom.
They are kept separate from the Gradio UI, which only renders their results.

## Build and setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.10-3.13 (`.python-version` pins 3.13).
Open a terminal in the repository root, then install the locked dependencies:

```powershell
uv sync --locked
```

This creates `.venv` with the runtime and development dependencies. The project is run
directly from its source files; there is no separate build or compilation step.

- **PyTorch / GPU:** `pyproject.toml` pulls `torch` from the PyTorch **CUDA 12.6** index
  (Windows/Linux). The default CUDA 12.8+ wheels dropped Pascal GPUs such as the Quadro P4000;
  cu126 still supports them and runs fine on newer cards. A CUDA GPU is used automatically
  when available, otherwise the CPU (the model is small, CPU is fine). On macOS, torch comes
  from PyPI and runs on CPU.
- **Audio decoding:** `soundfile` (bundled libsndfile >= 1.1) reads WAV, FLAC and MP3 without
  extra tools. If a file can't be decoded that way, [ffmpeg](https://ffmpeg.org/) on `PATH` is
  used as a fallback. Audio is mixed to mono and resampled to 16 kHz.
- **Model download:** the first run downloads ~95 MB into the Hugging Face cache.

No audio is included in the repo (copyright); use your own files. The tests generate synthetic tones.

## Run

```powershell
# Examples from the command line (any number of files)
uv run python -m examples.genre_pipeline     "path\to\song.mp3"
uv run python -m examples.genre_step_by_step "path\to\song.flac" --top-k 3   # prints tensor shapes

# Optionally overlap adjacent chunks (default: 0 seconds)
uv run python -m examples.genre_pipeline "path\to\song.mp3" --overlap-seconds 5

# Web UI: upload/record audio, pick an example, see overall + per-segment results
uv run python -m app.gradio_app      # then open http://127.0.0.1:7860

# Notebooks (one per example)
uv run --with jupyterlab jupyter lab notebooks   # or open them in VS Code with the .venv kernel
```

Long audio is split into ~30 s segments (the model's training clip length); each segment is
classified and the probabilities are averaged, weighted by segment length, for the overall result.
Both examples process equal-length segments in bounded batches and the UI reports progress as
each batch completes. Set `--overlap-seconds` in the CLI or **Chunk overlap** in the UI to a value
from zero to 29 seconds. This keeps at least one second of advance between overlapping chunks.
Overlapped audio contributes to each segment
containing it, so it is counted more than once in the overall average.

> GTZAN is small (1,000 clips) and dated. Treat the genre model as a teaching model:
> expect rough answers for modern music or genres outside the 10 classes.

## Layout

Design and contracts are in [`docs/DESIGN.md`](docs/DESIGN.md); AI agents start at [`AGENTS.md`](AGENTS.md).

```
examples/     the learning material (never imports the UI) - see examples/README.md
  __init__.py            GENRE_MODEL_ID and CHUNK_SECONDS constants
  genre_pipeline.py      A: transformers.pipeline("audio-classification")
  genre_step_by_step.py  B: AutoFeatureExtractor + AutoModelForAudioClassification, step by step
notebooks/    01_genre_pipeline.ipynb, 02_genre_step_by_step.ipynb - mirror the examples
core/         small shared plumbing
  audio.py     load_audio() -> mono float32 @ 16 kHz; chunk_audio() -> ~30 s chunks
  device.py    pick_device() -> "cuda" | "cpu"
  result.py    Prediction / SegmentResult / AnalysisResult + segment aggregation
  cli.py       the CLI every example shares
app/          Gradio UI only
  registry.py   the list of analyzers shown in the UI
  gradio_app.py renders any AnalysisResult
tests/        pytest; synthetic audio, model smoke tests marked `slow`
```

## Tests and lint

```powershell
uv run pytest              # fast tests: audio decoding (WAV/FLAC/MP3), chunking, aggregation
uv run pytest -m slow      # downloads the model; both examples agree on WAV/FLAC/MP3
uv run ruff check . ; uv run ruff format --check .
```

## Adding a new example

1. Add `examples/<name>.py` exposing `analyze(audio_path: str, top_k: int = 5, *,
   overlap_seconds: float = 0.0, progress: Callable[[int, int], None] | None = None)
   -> AnalysisResult`. Call `progress(completed, total)` after each batch when it is provided.
   Load audio with `core.audio`, build the result with `core.result.build_result`, and end with
   `if __name__ == "__main__": raise SystemExit(run_cli(analyze, "..."))`.
   Import only from `core` (a test enforces that examples never import `app` or `gradio`).
2. Add one `Analyzer(...)` line to `app/registry.py` - the UI needs no other change.
3. Optionally add a mirroring notebook, list it in `examples/README.md`, and add a `slow`
   smoke test in `tests/test_examples.py`.
