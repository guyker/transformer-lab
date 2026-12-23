# Design

How transformer-lab is put together and which contracts must hold when it changes. Setup and
run commands are in [`README.md`](../README.md); the reasons behind non-obvious choices are in
[`knowledge/`](knowledge/README.md).

## Goal

A playground: choose a Hugging Face Transformers example, tune its arguments, run it, and
inspect the source. The **examples are the product**: each one is a small file you can read top
to bottom. Everything else (shared helpers, CLI, UI, notebooks) exists to run and display them.

The catalog is a demonstration of what transformers can do, grouped by what the user does rather
than by architecture: Audio, Text, Image, Language, Generation, Vision + language, Video, Code
and Under the hood (`app.spec.GROUPS`). Each example also explains itself in an About tab:
what it does and demonstrates, the model, its settings, limits and links.

## Layers

```text
examples/<group>/  readable usage examples; one analyzer per file  imports: core only
core/              audio/image loading, chunking, device, results,  imports: no app, no examples
                   CLI, .env configuration
app/spec.py        the catalog schema (Analyzer, Input, Setting, Sample, About, GROUPS)
app/catalog/       one catalog module per group: data only, no UI code
app/registry.py    the assembled catalog, lookup and search
app/gradio_app.py  the workbench UI, built entirely from catalog entries
notebooks/         interactive mirrors of the audio examples        imports: core, examples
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

The model was fine-tuned on 30-second clips (`examples.audio.CHUNK_SECONDS`), so long audio is split.

- `overlap_seconds` defaults to 0. With overlap, each chunk must advance by at least
  `core.audio.MIN_OVERLAP_HOP_SECONDS` (1 s); this bounds the number of chunks for long files.
  The UI limits the field to 29 s.
- A final piece adding less than 5 s of new audio is merged into the previous chunk.
- Overlapped audio is counted in every chunk that contains it.

### Batching

`chunk_batches` defaults to `examples.audio.BATCH_SIZE` chunks per batch in the audio examples
and never mixes chunk
lengths, so no batch needs padding. Padding changes this model's output (see knowledge entry
K-001), and the two examples must give the same result as unbatched inference.

### Aggregation

Each chunk produces probabilities for **all** labels. `core.result.aggregate` averages them,
weighted by chunk duration, then `top_k` keeps the requested number of labels. Requesting only
the top labels per chunk would make the average wrong.

## The analyzer contract

An example module (`examples/<group>/<name>.py`) declares `MODEL_ID` (plus any other checkpoint
ids) and exposes `analyze(<inputs...>, <settings...>) -> <result>`:

- positional parameters without defaults are the inputs, in catalog order; the UI passes text as
  `str`, audio/image/video as a file path, multiple images as `list[str]` and tables as a
  `pandas.DataFrame` of strings;
- settings are keyword arguments whose defaults equal the catalog defaults;
- invalid input raises `ValueError` (or `OSError` for files) with a user-facing message;
- the model is loaded once with `functools.lru_cache` on `core.device.pick_device()`;
- it returns one of the result types in `core/result.py`, which the CLI (`core.cli.describe`) and
  the UI render without knowing the model;
- it ends with `run_single_cli(...)` (or `run_cli` for audio genre) so it runs without the UI;
- comments teach the model-specific steps, because the module is shown in **View code**.

A catalog entry (`app.spec.Analyzer`, in `app/catalog/<group>.py`) is data only: id (used in
links, `?example=<id>`), group, name, description, the `analyze` callable, `Input`s, `Setting`s
(number, text, choice or toggle; basic or advanced), the output kind, model ids, `About` content,
one-click `Sample`s (text or http(s) URLs fetched once into the cache), search keywords and, for
plots, the axis columns. `tests/test_catalog.py` checks every entry against its `analyze`
signature, the About fields, samples and teaching comments.

| Result type | Output kind | Shown as |
|---|---|---|
| `AnalysisResult` | `segments` | label scores plus a per-segment table |
| `ClassificationResult` | `labels` | label scores |
| `TextResult` | `text` | read-only text |
| `HighlightResult` | `highlight` | text with labelled spans |
| `ImageResult` / `AnnotatedImageResult` | `image` / `annotated` | image / image with boxes or masks |
| `AudioResult` | `audio` | audio player |
| `TableResult` | `table` | table |
| `GalleryResult` | `gallery` | captioned images |
| `PlotResult` | `lineplot` / `scatterplot` | chart |

Segmented analyzers (`segments`) also receive `progress(completed, total)`. The music genre
examples use `core.result.build_result` to aggregate chunk probabilities.

## The two genre examples

| Example | Shows | Must match |
|---|---|---|
| `genre_pipeline.py` (A) | `transformers.pipeline("audio-classification")` | B, within 1e-3 |
| `genre_step_by_step.py` (B) | `AutoFeatureExtractor` + `AutoModelForAudioClassification`, each tensor step | A |

Both use `examples.audio.GENRE_MODEL_ID`, the only place the model is chosen. When run from the CLI,
both print intermediate shapes.

## UI

`app/gradio_app.py` builds the whole workbench from the catalog, so adding an example needs no UI
code. Nothing is loaded until **Run**, and runs never start automatically.

- sidebar: search (name, group, task, model, keywords), an Overview button, and one collapsible
  section per group listing its examples; the selection is kept in the URL (`?example=<id>`) so
  an example can be linked and the browser history works;
- overview: one card per group with its examples;
- experiment header: group, name, description, **Copy link**, and a strip with the task, model,
  size and first-run download;
- inputs from the entry's `Input`s, one-click sample buttons, basic settings, and an
  **Advanced settings** section; **Run** and **Reset defaults**;
- tabs: **Results** (the output for the result type plus run details), **About** (generated from
  `About`, the settings table and model links), **Code** (read-only module source and the
  settings of the last run) and **History** (the last 20 runs in this browser tab; it resets when
  the page reloads);
- progress: shown on one output only (`show_progress_on`), updated per batch for genre;
- each run clears the previous output first and is numbered, so a fast repeat run is visible;
- runs without progress updates display a warning after 15 seconds; they continue running rather
  than being forcibly cancelled, and the first run may need to download the model;
- errors remain visible in the results; unexpected failures are logged in the app terminal.

## Device and environment

`pick_device()` returns `cuda` when PyTorch can run a small operation on the GPU, otherwise `cpu`.
PyTorch comes from the CUDA 12.6 wheel index on Windows and Linux (see knowledge entry K-003).
Examples run in fp32 and are chosen to fit an 8 GB Pascal GPU (under about 1 B parameters).

`core.config.load_env()` reads `KEY=value` lines from the repository `.env` (not committed; see
`.env.example`) before Hugging Face libraries are imported; real environment variables win. Set
`HF_HOME` there to keep model downloads and fetched samples on a larger drive.

## Tests

| Suite | Runs | Covers |
|---|---|---|
| `uv run pytest` | Default, no model download | Catalog integrity for every entry, decoding of generated audio, chunking, batching, aggregation, CLI and UI wiring with fakes, example/UI isolation, per-group validation |
| `uv run pytest -m slow` | Downloads models | Each example on a small real input; both genre examples agree on every format and with overlap; batched equals unbatched |

Tests generate synthetic audio; no copyrighted audio is stored in the repository.

## Adding an experiment

1. Add a standalone `examples/<group>/<name>.py` with `MODEL_ID`, a runnable command and teaching
   comments explaining model-specific preprocessing, inference and output.
2. Add an `Analyzer` to `app/catalog/<group>.py` with complete `About` content and samples.
   Reuse an existing result type when it fits; a new one also needs `render` and `describe`.
3. Add focused tests, a row in `examples/README.md`, and a notebook when it helps teach the model.
4. Update this document if the contract or data flow changes.

## Planned, not built

The Science modules (`examples/science/`: ESM-2 protein and ChemBERTa molecule fill-mask) run
from the command line but have no catalog entries yet, so the Science group is hidden.

Heavier checkpoints left out to stay within an 8 GB GPU and a modest download: MusicGen, MMS
language ID, Whisper small, BLIP, TrOCR base, Donut, SmolVLM, Qwen 0.5B chat and coder, and time
series forecasting (TimesFM, Chronos).
