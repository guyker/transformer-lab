# Design

How transformer-lab is put together and which contracts must hold when it changes. Setup and
run commands are in [`README.md`](../README.md); the reasons behind non-obvious choices are in
[`knowledge/`](knowledge/README.md).

## Goal

A playground: choose a Hugging Face Transformers example, tune its arguments, run it, and
inspect the source. The **examples are the product**: each one is a small file you can read top
to bottom. Everything else (shared helpers, CLI, UI, notebooks) exists to run and display them.

The catalog groups by input modality, not model architecture: Audio (genre, speech commands,
transcription), Text (sentiment, emotion, zero-shot topics), and Image (ViT and ResNet-50).

## Layers

```text
examples/   readable usage examples; one analyzer per file      imports: core only
core/       audio loading, chunking, device, result format, CLI  imports: no app, no examples
app/        Gradio UI and the analyzer registry                  imports: core, examples
notebooks/  interactive mirrors of the audio examples            imports: core, examples
tests/      fast tests (default) and real-model tests (-m slow)
```

Dependencies point one way: `app -> examples -> core`. Examples must never import `app` or
`gradio`; `tests/test_result.py` enforces this.

## Data flow

```text
audio file (WAV/FLAC/MP3)
  -> core.audio.load_audio       mono float32 at the model's sampling rate (16 kHz)
  -> core.audio.chunk_audio      ~30 s chunks, optional overlap
  -> core.audio.chunk_batches    small batches of equal-length chunks
  -> model                       one {label: probability} mapping per chunk
  -> core.result.build_result    duration-weighted average + top-k -> AnalysisResult
  -> CLI text (core.cli) | Gradio label + segment table (app.gradio_app)
```

### Audio loading

`load_audio` decodes with `soundfile` (libsndfile reads WAV, FLAC and MP3), mixes to mono and
resamples with `soxr`. If libsndfile cannot decode a file and `ffmpeg` is on `PATH`, ffmpeg
decodes, downmixes and resamples instead. Missing files raise `FileNotFoundError`; undecodable or
empty audio raises `ValueError`. Both are shown to the user by the CLI and the UI.

### Chunking

The model was fine-tuned on 30-second clips (`examples.CHUNK_SECONDS`), so long audio is split.

- `overlap_seconds` defaults to 0. With overlap, each chunk must advance by at least
  `core.audio.MIN_OVERLAP_HOP_SECONDS` (1 s); this bounds the number of chunks for long files.
  The UI limits the field to 29 s.
- A final piece adding less than 5 s of new audio is merged into the previous chunk.
- Overlapped audio is counted in every chunk that contains it.

### Batching

`chunk_batches` defaults to `examples.BATCH_SIZE` chunks per batch in the audio examples
and never mixes chunk
lengths, so no batch needs padding. Padding changes this model's output (see knowledge entry
K-001), and the two examples must give the same result as unbatched inference.

### Aggregation

Each chunk produces probabilities for **all** labels. `core.result.aggregate` averages them,
weighted by chunk duration, then `top_k` keeps the requested number of labels. Requesting only
the top labels per chunk would make the average wrong.

## The analyzer contract

The catalog in `app/registry.py` associates a stable ID, modality, name, callable, and typed
numeric settings with each example. The workbench passes the input as the first positional
argument and validated settings by keyword. Segmented analyzers also receive a progress callback.
Setting names match the callable's keyword arguments. Models and factories stay in `examples/`.

The music genre examples expose:

```python
def analyze(
    audio_path: str,
    top_k: int = 5,
    *,
    overlap_seconds: float = 0.0,
    batch_size: int = 2,
    progress: Callable[[int, int], None] | None = None,
) -> AnalysisResult
```

- `progress(completed_chunks, total_chunks)` is called after each batch, when provided.
- Load the model once with `functools.lru_cache`; the UI calls `analyze` repeatedly.
- Choose the device with `core.device.pick_device()`.
- Build the return value with `core.result.build_result`.
- Use `run_cli(...)` for the shared audio command line.

`AnalysisResult` (`core/result.py`) holds the characteristic name, model id, device, audio length,
elapsed time, overall top-k predictions, and per-segment start/end with top-k predictions. The CLI
and UI render any `AnalysisResult` without knowing which model produced it. Speech commands,
text, and image classifiers return a `ClassificationResult` with overall scores and metadata but
no timeline. Whisper returns `TranscriptResult` with plain text and metadata; even an empty
transcript is a valid result, distinct from an error.

## The two genre examples

| Example | Shows | Must match |
|---|---|---|
| `genre_pipeline.py` (A) | `transformers.pipeline("audio-classification")` | B, within 1e-3 |
| `genre_step_by_step.py` (B) | `AutoFeatureExtractor` + `AutoModelForAudioClassification`, each tensor step | A |

Both use `examples.GENRE_MODEL_ID`, the only place the model is chosen. When run from the CLI,
both print intermediate shapes.

## UI

`app/gradio_app.py` builds a left-hand group selector and filtered example list from the registry.
The workbench renders the selected input and numeric settings, plus **Reset defaults**, without
loading the model. Inference happens only on **Run**.

- inputs: uploaded/recorded audio, English text, or an uploaded image, plus numeric settings;
- outputs: overall label scores, a segment table for genre, or a read-only transcript for Whisper;
- **View code**: read-only, commented Python source resolved from the registered module, and
  settings from the last successful run in the current view; it never reads a user-supplied path;
- progress: shown on one output only (`show_progress_on`), updated per batch for genre;
- runs without progress updates display a warning after 15 seconds; they continue running rather
  than being forcibly cancelled, and the first run may need to download the model;
- errors remain visible in the results; unexpected failures are logged in the app terminal.

## Device and environment

`pick_device()` returns `cuda` when PyTorch can run a small operation on the GPU, otherwise `cpu`.
PyTorch comes from the CUDA 12.6 wheel index on Windows and Linux (see knowledge entry K-003).

## Tests

| Suite | Runs | Covers |
|---|---|---|
| `uv run pytest` | Default, no model download | Decoding of generated WAV/FLAC/MP3, chunking, batching, aggregation, CLI and UI wiring with fakes, example/UI isolation |
| `uv run pytest -m slow` | Downloads the model | Both examples agree on every format and with overlap; batched equals unbatched |

Tests generate synthetic audio; no copyrighted audio is stored in the repository.

## Adding an experiment

1. Add a standalone `examples/<name>.py` with a runnable command and teaching comments
   explaining model-specific preprocessing, inference, and output.
2. If it uses a new model, add its id as a constant in `examples/__init__.py`.
3. Register it with its modality, settings, and output kind. Reuse an existing input component
   or renderer when the contract matches; do not force new result types into classification scores.
4. Add a row in `examples/README.md`, focused tests, and a notebook when it helps teach the model.
5. Update this document if the contract or data flow changes.

## Planned, not built

Potential experiments: BPM/key, instrument tagging, and CLAP zero-shot labels.
