"""Look up catalog entries. The schema is in ``app.spec``; the entries are in ``app.catalog``."""

from __future__ import annotations

from app.catalog import ANALYZERS
from app.spec import GROUPS, About, Analyzer, Input, Sample, Setting

__all__ = [
    "ANALYZERS",
    "GROUPS",
    "About",
    "Analyzer",
    "Input",
    "Sample",
    "Setting",
    "catalog_choices",
    "get_analyzer",
    "search",
]


def catalog_choices(group: str) -> list[tuple[str, str]]:
    return [(analyzer.name, analyzer.id) for analyzer in ANALYZERS if analyzer.group == group]


def search(query: str) -> list[Analyzer]:
    """Examples whose name, group, task, models or keywords contain every word of ``query``."""
    words = query.lower().split()
    return [a for a in ANALYZERS if all(word in a.search_text for word in words)]


def get_analyzer(analyzer_id: str) -> Analyzer:
    for analyzer in ANALYZERS:
        if analyzer.id == analyzer_id:
            return analyzer
    raise KeyError(f"Unknown analyzer: {analyzer_id}")
