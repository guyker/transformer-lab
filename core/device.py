"""Pick where to run the model: the GPU when PyTorch can use it, otherwise the CPU."""

from __future__ import annotations

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def pick_device() -> str:
    """Return ``"cuda"`` if a usable CUDA GPU is present, else ``"cpu"``.

    "Usable" also means this PyTorch build has kernels for the GPU's architecture
    (older GPUs may be dropped by newer builds), so we run one tiny operation to check.
    """
    if not torch.cuda.is_available():
        return "cpu"
    try:
        (torch.ones(1, device="cuda") + 1).item()
    except RuntimeError:
        return "cpu"
    return "cuda"
