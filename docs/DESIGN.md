# Design

How transformer-lab is put together and which contracts must hold when it changes. Setup and
run commands are in [`README.md`](../README.md); the reasons behind non-obvious choices are in
[`knowledge/`](knowledge/README.md).

## Goal

A learning project: give it an audio file and get music characteristics back from Hugging Face
Transformers models. The **examples are the product**: each one is a small file you can read top
to bottom. Everything else (shared helpers, CLI, UI, notebooks) exists to run and display them.

The first characteristic is music genre (10 GTZAN classes) using
`sanchit-gandhi/distilhubert-finetuned-gtzan`. More characteristics will be added as new examples.

## Layers

```text
examples/   readable usage examples; one analyzer per file      imports: core only
core/       audio loading, chunking, device, result format, CLI  imports: no app, no examples
app/        Gradio UI and the analyzer registry                  imports: core, examples
notebooks/  one notebook per example, mirroring its steps        imports: core, examples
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

`chunk_batches` yields at most `examples.BATCH_SIZE` chunks per batch and never mixes chunk
lengths, so no batch needs padding. Padding changes this model's output (see knowledge entry
K-001), and the two examples must give the same result as unbatched inference.

### Aggregation

Each chunk produces probabilities for **all** labels. `core.result.aggregate` averages them,
weighted by chunk duration, then `top_k` keeps the requested number of labels. Requesting only
the top labels per chunk would make the average wrong.

## The analyzer contract

Every example module exposes:

```python
def analyze(
    audio_path: str,
    top_k: int = 5,
    *,
    overlap_seconds: float = 0.0,
    progress: Callable[[int, int], None] | None = None,
) -> AnalysisResult
```

- `progress(completed_chunks, total_chunks)` is called after each batch, when provided.
- Load the model once with `functools.lru_cache`; the UI calls `analyze` repeatedly.
- Choose the device with `core.device.pick_device()`.
- Build the return value with `core.result.build_result`.
- End the module with `run_cli(...)` so it runs as `python -m examples.<name>`.

`AnalysisResult` (`core/result.py`) holds the characteristic name, model id, device, audio length,
elapsed time, overall top-k predictions, and per-segment start/end with top-k predictions. The CLI
and UI render any `AnalysisResult` without knowing which model produced it.

## The two genre examples

| Example | Shows | Must match |
|---|---|---|
| `genre_pipeline.py` (A) | `transformers.pipeline("audio-classification")` | B, within 1e-3 |
| `genre_step_by_step.py` (B) | `AutoFeatureExtractor` + `AutoModelForAudioClassification`, each tensor step | A |

Both use `examples.GENRE_MODEL_ID`, the only place the model is chosen. When run from the CLI,
both print intermediate shapes.

## UI

`app/registry.py` lists the analyzers (`ANALYZERS`). `app/gradio_app.py` builds the page from that
list and renders results generically:

- inputs: upload or record audio, analyzer dropdown, top-k slider, chunk overlap;
- outputs: overall label scores, per-segment table, summary with model, device and timing;
- progress: shown on the **Overall** output only (`show_progress_on`), updated per batch;
- expected errors (`OSError`, `ValueError`) are shown with `gr.Error`.

## Device and environment

`pick_device()` returns `cuda` when PyTorch can run a small operation on the GPU, otherwise `cpu`.
PyTorch comes from the CUDA 12.6 wheel index on Windows and Linux (see knowledge entry K-003).

## Tests

| Suite | Runs | Covers |
|---|---|---|
| `uv run pytest` | Default, no model download | Decoding of generated WAV/FLAC/MP3, chunking, batching, aggregation, CLI and UI wiring with fakes, example/UI isolation |
| `uv run pytest -m slow` | Downloads the model | Both examples agree on every format and with overlap; batched equals unbatched |

Tests generate synthetic audio; no copyrighted audio is stored in the repository.

## Adding a characteristic

1. Add `examples/<name>.py` implementing the analyzer contract above.
2. If it uses a new model, add its id as a constant in `examples/__init__.py`.
3. Add one `Analyzer(...)` entry to `app/registry.py`; the UI needs no other change.
4. Add a mirroring notebook, a row in `examples/README.md`, and a slow smoke test.
5. Update this document if the contract or data flow changes.

## Planned, not built

From the original plan: BPM and key (with a non-transformer baseline for comparison), instrument
tagging (AST/AudioSet), CLAP zero-shot labels, and a fine-tuning example.
