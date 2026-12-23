"""Readable, runnable usage examples, one package per catalog group.

Each module exposes an ``analyze`` function, declares the checkpoint it runs as ``MODEL_ID`` (or
``MODEL_IDS``), and runs on its own with ``uv run python -m examples.<group>.<name>``. Examples
import only from ``core``, never from ``app`` or ``gradio``.
"""

import core  # noqa: F401  (applies .env, e.g. HF_HOME, before any Hugging Face import)
