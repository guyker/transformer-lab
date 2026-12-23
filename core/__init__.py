"""Tiny shared plumbing for the examples: loading inputs, device choice, result types.

Nothing in here knows about a specific model or about the UI. Importing ``core`` first applies
per-machine settings from ``.env`` (for example ``HF_HOME``) before any Hugging Face import.
"""

from core import config as config
