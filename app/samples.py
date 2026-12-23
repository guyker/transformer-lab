"""Download sample inputs on demand, so the repository never stores media files."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

USER_AGENT = "transformer-lab/0.1 (+https://github.com/guyker/transformer-lab)"


def cache_dir() -> Path:
    root = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    return Path(root) / "transformer-lab-samples"


def fetch(url: str, timeout: float = 30) -> str:
    """Return a local path for ``url``, downloading it once into the sample cache."""
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"Samples must be http(s) URLs: {url}")
    suffix = Path(url.split("?")[0]).suffix[:8]
    path = cache_dir() / f"{hashlib.sha256(url.encode()).hexdigest()[:16]}{suffix}"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            data = response.read()
        partial = path.with_suffix(path.suffix + ".part")
        partial.write_bytes(data)
        partial.replace(path)
    return str(path)
