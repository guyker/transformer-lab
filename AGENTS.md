# AGENTS.md

Router for AI agents and new developers. Read this first; detail lives in the linked files.

## What this repository is

transformer-lab is a playground for Hugging Face models across audio, text, and image tasks. The
**readable examples** in `examples/` are the product; `core/`, `app/` and `notebooks/` exist to
run and display them. Keep every example small, commented and runnable on its own.

## Map

| Folder | What it is | Read first |
|---|---|---|
| `examples/<group>/` | One analyzer per file; imports only `core` | `docs/DESIGN.md` (analyzer contract), `examples/README.md` |
| `core/` | Audio/image loading, chunking, batching, device, result types, shared CLI, `.env` config | `docs/DESIGN.md` (data flow) |
| `app/` | Catalog schema (`spec.py`), per-group catalog entries (`catalog/`), registry, Gradio UI | `docs/DESIGN.md` (analyzer contract, UI) |
| `notebooks/` | One notebook per example, mirroring its steps | the matching example |
| `tests/` | Fast tests by default; real-model tests marked `slow` | `docs/DESIGN.md` (tests) |

## Rules that must hold

- Dependencies point one way: `app -> examples -> core`. Examples never import `app` or `gradio`.
- Examples keep their inference runnable independently of the UI. See `docs/DESIGN.md` for
  the catalog contract and supported result types.
- Every module displayed in **View code** must include clear teaching comments explaining the
  model-specific steps and why they matter. Include a runnable usage example and explain input
  limits or settings where they affect the output; do not comment obvious Python syntax.
- Each example module declares its checkpoint as `MODEL_ID`; catalog entries list every model id
  they use. Shared audio genre constants live in `examples/audio/__init__.py`.
- Catalog entries are data only; the UI must not special-case an example. Every entry needs
  complete `About` content; `tests/test_catalog.py` must pass.
- Keep models small enough for an 8 GB Pascal GPU in fp32 (under about 1 B parameters).
- Classify every label per chunk, then aggregate; never average only the top-k labels.
- Batch only equal-length chunks; never pad (K-001).
- Keep the pipeline and step-by-step examples in agreement; the slow tests check this.
- Never commit audio files; tests generate synthetic audio.
- Commits use the repository's configured Git identity.

## Build and test

Requires `uv`; Python 3.13 is pinned. Run from the repository root:

```powershell
uv sync --locked                                   # install (no separate build step)
uv run pytest                                      # fast tests, no model download
uv run pytest -m slow                              # downloads the model; real inference
uv run ruff check . ; uv run ruff format --check . # lint and format (includes notebooks)
uv run python -m app.gradio_app                    # UI at http://127.0.0.1:7860
uv run python -m examples.audio.genre_pipeline "path\to\song.mp3" --overlap-seconds 5
```

Environment notes: PyTorch comes from the CUDA 12.6 index for Pascal GPU support (K-003). The
first run of an example may download its checkpoint to the Hugging Face cache; set `HF_HOME` in the
local, uncommitted `.env` (see `.env.example`) to move the cache.

## Where knowledge lives

| Kind | Where | Changes how |
|---|---|---|
| What the system is: layers, data flow, contracts | `docs/DESIGN.md` | Rewritten in the same change as the code |
| How to set up and run it | `README.md` | Rewritten |
| Why: decisions, traps, constraints | `docs/knowledge/` (query by concept; do not load the full index) | Appended; maintain only affected facts |
| Rules for changing it | This file and `.github/instructions/*.instructions.md` | Rewritten |
| Issues and change history | Commits and pull requests | Closed, not edited |

Precedence: the code shows current behaviour, `docs/DESIGN.md` intended behaviour, and a live
knowledge entry the reason. If they disagree, say so and fix the stale one.

## Before changing code

1. Read the relevant sections of `docs/DESIGN.md`.
2. For substantive changes, search knowledge by concept:
   `& "$HOME\.copilot\skills\project-memory\scripts\kb.ps1" search <words>`. Usually 1-3 entries
   are enough. If the tool is unavailable, read `docs/knowledge/index.md` and the entry files.
3. Something that looks wrong may be deliberate; check the knowledge base before calling it a bug.

## After changing code

- Update `docs/DESIGN.md` when the contract, data flow or UI behaviour changes.
- Add a knowledge entry only for an important, non-obvious lesson not captured elsewhere.
- Keep `README.md` and `examples/README.md` in step with commands and examples.
