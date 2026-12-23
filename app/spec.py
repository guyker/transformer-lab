"""The catalog schema: what the workbench needs to know to build, run and explain an example.

A catalog entry is data only. The UI builds inputs, settings, the result display, the About tab and
the sample buttons from it, so adding an example never requires UI code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from inspect import getmodule, getsource
from typing import Literal

InputKind = Literal["text", "audio", "image", "images", "video", "table"]
OutputKind = Literal[
    "labels", "segments", "text", "highlight", "image", "annotated", "audio", "table",
    "gallery", "lineplot", "scatterplot",
]  # fmt: skip

GROUPS: dict[str, str] = {
    "Audio": "Classify, transcribe and synthesise sound and speech.",
    "Text": "Classify English and multilingual text, find entities, fill in blanks.",
    "Image": "Classify, detect, segment, estimate depth and upscale images.",
    "Language": "Text in, text out: summarise, translate, follow instructions, answer questions.",
    "Generation": "Open-ended text generation and the settings that shape it.",
    "Vision + language": "Models that connect images and words: captions, OCR, visual questions.",
    "Video": "Recognise actions in short video clips.",
    "Code": "Models that read source code.",
    "Under the hood": "See tokens, probabilities, attention and embeddings directly.",
}


@dataclass(frozen=True)
class Input:
    """One positional argument of ``analyze``, shown as an input component."""

    kind: InputKind
    label: str
    placeholder: str = ""
    lines: int = 4
    headers: tuple[str, ...] = ()  # column names for a table input


@dataclass(frozen=True)
class Setting:
    """One keyword argument of ``analyze``: a number, text, choice or on/off switch."""

    argument: str
    label: str
    default: int | float | str | bool
    help: str
    minimum: int | float | None = None
    maximum: int | float | None = None
    step: int | float | None = None
    choices: tuple[str, ...] = ()
    advanced: bool = False  # shown in the collapsed "Advanced" section

    @property
    def kind(self) -> Literal["number", "text", "choice", "toggle"]:
        if isinstance(self.default, bool):
            return "toggle"
        if isinstance(self.default, str):
            return "choice" if self.choices else "text"
        return "number"

    @property
    def range_text(self) -> str:
        if self.kind == "choice":
            return ", ".join(self.choices)
        if self.kind == "number":
            return f"{self.minimum} – {self.maximum}"
        return "on / off" if self.kind == "toggle" else "free text"

    def parse(self, value: object) -> int | float | str | bool:
        if self.kind == "toggle":
            return bool(value)
        if self.kind == "text":
            text = "" if value is None else str(value).strip()
            if not text:
                raise ValueError(f"{self.label} cannot be empty.")
            return text
        if self.kind == "choice":
            if value not in self.choices:
                raise ValueError(f"{self.label} must be one of: {', '.join(self.choices)}.")
            return str(value)
        if value is None or not self.minimum <= value <= self.maximum:  # type: ignore[operator]
            raise ValueError(f"{self.label} must be between {self.minimum} and {self.maximum}.")
        if isinstance(self.default, int):
            if value != int(value):  # type: ignore[call-overload]
                raise ValueError(f"{self.label} must be a whole number.")
            return int(value)  # type: ignore[call-overload]
        return float(value)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Sample:
    """A one-click example input. Values may be text, or an http(s) URL fetched on demand."""

    title: str
    values: tuple[str, ...]


@dataclass(frozen=True)
class About:
    """Everything the About tab shows besides the settings table and model links."""

    task: str  # Hugging Face task id, e.g. "token-classification"; links to /tasks/<task>
    summary: str  # what the example does, in one or two sentences
    demonstrates: str  # the transformer idea or ability it shows
    how: tuple[str, ...]  # the steps the code performs, in order
    architecture: str  # e.g. "BERT encoder (12 layers) with a token classification head"
    parameters: str  # e.g. "110 M"
    download: str  # approximate first-run download, e.g. "~430 MB"
    license: str
    limits: str  # input limits that affect the output
    limitations: str  # known weaknesses and biases
    tips: tuple[str, ...] = ()  # things to try
    links: tuple[tuple[str, str], ...] = ()  # extra (title, url): paper, docs, dataset


@dataclass(frozen=True)
class Analyzer:
    id: str  # stable; used in links (?example=<id>) and tests
    group: str  # a key of GROUPS
    name: str
    description: str  # one line, shown under the title
    analyze: Callable[..., object]
    inputs: tuple[Input, ...]
    settings: tuple[Setting, ...]
    output: OutputKind
    models: tuple[str, ...]  # Hugging Face Hub ids, linked from the About tab
    about: About
    samples: tuple[Sample, ...] = ()
    output_label: str = "Result"
    keywords: tuple[str, ...] = field(default=())  # extra search terms
    # For lineplot / scatterplot outputs: (x column, y column, series column or None).
    plot: tuple[str, str, str | None] = ("x", "y", None)

    def source(self) -> tuple[str, str]:
        module = getmodule(self.analyze)
        if module is None:
            raise OSError(f"Cannot locate the source for {self.name}.")
        return f"{module.__name__.replace('.', '/')}.py", getsource(module)

    @property
    def search_text(self) -> str:
        return " ".join(
            (self.name, self.group, self.description, self.about.task, *self.models, *self.keywords)
        ).lower()
