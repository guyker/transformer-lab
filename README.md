# transformer-lab

A playground for Hugging Face models. Try **Audio** for music genre, speech commands, and
transcription; **Text** for sentiment, emotion, and zero-shot topics; or **Image** to compare
ViT with ResNet-50. Tune the settings and inspect the commented Python that actually runs.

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
  when available, otherwise the CPU (larger checkpoints may run more slowly). On macOS, torch comes
  from PyPI and runs on CPU.
- **Audio decoding:** `soundfile` (bundled libsndfile >= 1.1) reads WAV, FLAC and MP3 without
  extra tools. If a file can't be decoded that way, [ffmpeg](https://ffmpeg.org/) on `PATH` is
  used as a fallback. Audio is mixed to mono and resampled to 16 kHz.
- **Model downloads:** each checkpoint is downloaded to the Hugging Face cache on first use.

No audio is included in the repo (copyright); use your own files. The tests generate synthetic tones.

## Run

```powershell
# Examples from the command line (any number of files)
uv run python -m examples.genre_pipeline     "path\to\song.mp3"
uv run python -m examples.genre_step_by_step "path\to\song.flac" --top-k 3   # prints tensor shapes

# Optionally overlap adjacent chunks (default: 0 seconds)
uv run python -m examples.genre_pipeline "path\to\song.mp3" --overlap-seconds 5

# More examples from the command line
uv run python -m examples.text_sentiment "I enjoyed this film." --max-length 64
uv run python -m examples.speech_transcription "path\to\speech.wav" --max-new-tokens 192
uv run python -m examples.image_vit "path\to\photo.jpg" --top-k 3

# Web workbench
uv run python -m app.gradio_app      # then open http://127.0.0.1:7860

# Notebooks
uv run --with jupyterlab jupyter lab notebooks   # or open them in VS Code with the .venv kernel
```

Choose a **Group** and example in the left catalog. Adjust the settings and select **Run**.
**Reset defaults** restores the selected example's settings without clearing the input.
**View code** shows the read-only example module and the settings used in the last successful run
of that example in the current view.

In the music genre examples, long audio is split into ~30 s segments; each segment is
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
  __init__.py            model IDs and audio defaults
  genre_pipeline.py      A: transformers.pipeline("audio-classification")
  genre_step_by_step.py  B: AutoFeatureExtractor + AutoModelForAudioClassification, step by step
  text_sentiment.py      English sentiment with transformers.pipeline("text-classification")
  ...                    more audio, text, and image examples listed in examples/README.md
notebooks/    interactive mirrors of the audio examples
core/         small shared plumbing
  audio.py     load_audio() -> mono float32 @ 16 kHz; chunk_audio() -> ~30 s chunks
  device.py    pick_device() -> "cuda" | "cpu"
  result.py    Prediction / SegmentResult / AnalysisResult + segment aggregation
  cli.py       shared audio CLI
app/          Gradio UI only
  registry.py   example catalog and parameter definitions
  gradio_app.py workbench for classification and speech transcription
tests/        pytest; synthetic audio, model smoke tests marked `slow`
```

## Tests and lint

```powershell
uv run pytest              # fast tests: audio decoding (WAV/FLAC/MP3), chunking, aggregation
uv run pytest -m slow      # downloads the model; both examples agree on WAV/FLAC/MP3
uv run ruff check . ; uv run ruff format --check .
```

## Adding a new example

Add a standalone Python module under `examples/` and register its callable and settings in
`app/registry.py`. The workbench already supports audio, text, and image inputs, plus
classification scores and transcripts. Include clear teaching comments in the source.
See [the analyzer contract](docs/DESIGN.md#the-analyzer-contract).
