"""Per-machine settings read from an optional ``.env`` file in the repository root.

Hugging Face libraries read ``HF_HOME`` when they are first imported, so this module must be
imported before ``transformers``, ``huggingface_hub`` or ``gradio``. The ``app`` and ``examples``
packages do that in their ``__init__.py``. Real environment variables win over ``.env`` values.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_env(path: Path = ENV_FILE) -> dict[str, str]:
    """Apply ``KEY=value`` lines from ``path`` without overriding existing variables."""
    applied: dict[str, str] = {}
    if not path.is_file():
        return applied
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        value = value.strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value
            applied[key] = value
    return applied


load_env()
