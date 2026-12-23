# transformer-lab

A playground that demonstrates what Hugging Face transformers can do, across nine groups: Audio,
Text, Image, Language, Generation, Vision + language, Video, Code and Under the hood.
Pick an example, try a sample or your own input, tune its settings, read what it does and how
in **About**, and inspect the commented Python that actually runs in **Code**.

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
  To keep the cache on another drive, copy `.env.example` to `.env` and set `HF_HOME`, e.g.
  `HF_HOME=Q:\models\huggingface`. `.env` is per machine and not committed; a real environment
  variable overrides it. Sample inputs fetched by the UI are cached there too.

No audio is included in the repo (copyright); use your own files. The tests generate synthetic tones.

## Run

```powershell
# Examples from the command line (any number of files)
uv run python -m examples.audio.genre_pipeline     "path\to\song.mp3"
uv run python -m examples.audio.genre_step_by_step "path\to\song.flac" --top-k 3   # prints tensor shapes

# Optionally overlap adjacent chunks (default: 0 seconds)
uv run python -m examples.audio.genre_pipeline "path\to\song.mp3" --overlap-seconds 5

# More examples from the command line
uv run python -m examples.text.sentiment "I enjoyed this film." --max-length 64
uv run python -m examples.audio.speech_transcription "path\to\speech.wav" --max-new-tokens 192
uv run python -m examples.image.vit "path\to\photo.jpg" --top-k 3

# Web workbench
uv run python -m app.gradio_app      # then open http://127.0.0.1:7860

# Notebooks
uv run --with jupyterlab jupyter lab notebooks   # or open them in VS Code with the .venv kernel
```

Search or open a group in the left sidebar and choose an example (or start from **Overview**).
Fill in the input or select a sample, adjust the settings (rarely changed ones are under
**Advanced settings**) and select **Run**; models load on the first run only. **Reset defaults**
restores the settings without clearing the input. The tabs show **Results**, **About** (what the
example does and demonstrates, its model, settings, limits and links), **Code** (the read-only
module and the settings of the last run) and **History** (recent runs in this browser tab).
**Copy link** copies a URL that opens the same example (`?example=<id>`).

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
  audio/ text/ image/ language/ generation/ vision_language/ video/ code/ internals/
  science/     command-line only for now (not yet in the UI catalog)
               one package per group, one example per module, each with its MODEL_ID
notebooks/    interactive mirrors of the audio examples
core/         small shared plumbing
  audio.py     load_audio() -> mono float32 @ 16 kHz; chunk_audio() -> ~30 s chunks
  image.py     load_rgb()
  device.py    pick_device() -> "cuda" | "cpu"
  result.py    result types (scores, text, highlights, images, audio, tables, plots)
  cli.py       shared command line for every example
  config.py    reads .env (HF_HOME) before Hugging Face is imported
app/          Gradio UI only
  spec.py       catalog schema: Analyzer, Input, Setting, Sample, About, GROUPS
  catalog/      one module of catalog entries per group
  registry.py   the assembled catalog, lookup and search
  gradio_app.py the workbench, built from the catalog
tests/        pytest; catalog checks, synthetic audio, model smoke tests marked `slow`
```

## Tests and lint

```powershell
uv run pytest              # fast: catalog integrity, audio decoding, chunking, UI wiring
uv run pytest -m slow      # downloads models; runs every example on a small real input
uv run ruff check . ; uv run ruff format --check .
```

## Adding a new example

Add a standalone module under `examples/<group>/` with its `MODEL_ID`, teaching comments and a
command-line entry point, then add its catalog entry (inputs, settings, output, About, samples) to
`app/catalog/<group>.py`. No UI code is needed. `tests/test_catalog.py` checks the entry.
See [the analyzer contract](docs/DESIGN.md#the-analyzer-contract).
