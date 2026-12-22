---
id: K-003
kind: constraint
title: "PyTorch must come from the CUDA 12.6 index to keep Pascal GPUs working"
area: [Environment]
status: active
created: 2026-12-22
reviewed: 2026-12-22
cites:
  - path: pyproject.toml
  - path: core/device.py
    symbol: pick_device
---

**Fact:** `pyproject.toml` takes `torch` from `https://download.pytorch.org/whl/cu126` on
Windows and Linux. The default CUDA 12.8+ wheels dropped Pascal GPUs; the development machine has
a Quadro P4000 (Pascal), on which the cu126 build runs inference on CUDA. `pick_device` also runs
a small CUDA operation and falls back to CPU if the installed build has no kernels for the GPU.

**Why it matters:** Removing the index source or switching to a newer CUDA wheel makes the GPU
unusable on Pascal hardware; the app silently falls back to the much slower CPU.

**Rejected:** default PyPI/CUDA 12.8+ wheels (no Pascal kernels); CPU-only wheels (no GPU).
