"""The full catalog, in display order. Each group module defines its own ``ANALYZERS``."""

from __future__ import annotations

from app.catalog import (
    audio,
    code,
    generation,
    image,
    internals,
    language,
    text,
    video,
    vision_language,
)
from app.spec import Analyzer

ANALYZERS: tuple[Analyzer, ...] = (
    *audio.ANALYZERS,
    *text.ANALYZERS,
    *image.ANALYZERS,
    *language.ANALYZERS,
    *generation.ANALYZERS,
    *vision_language.ANALYZERS,
    *video.ANALYZERS,
    *code.ANALYZERS,
    *internals.ANALYZERS,
)
