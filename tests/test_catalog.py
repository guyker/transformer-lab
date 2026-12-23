"""Catalog integrity: every entry is buildable, runnable and explained, without loading models."""

from __future__ import annotations

import inspect
import re
from importlib import import_module

import pytest

from app.registry import ANALYZERS, GROUPS, get_analyzer, search
from app.spec import Analyzer

IDS = [analyzer.id for analyzer in ANALYZERS]


def test_ids_are_unique_and_url_safe():
    assert len(IDS) == len(set(IDS))
    assert all(re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", analyzer_id) for analyzer_id in IDS)


def test_every_group_has_examples_and_groups_are_in_order():
    groups = [analyzer.group for analyzer in ANALYZERS]
    assert set(groups) == set(GROUPS)
    order = list(GROUPS)
    assert groups == sorted(groups, key=order.index), "keep catalog entries grouped, in order"


@pytest.mark.parametrize("analyzer", ANALYZERS, ids=IDS)
def test_settings_match_the_analyze_signature(analyzer: Analyzer):
    parameters = inspect.signature(analyzer.analyze).parameters
    positional = [
        name
        for name, parameter in parameters.items()
        if parameter.default is inspect.Parameter.empty
        and parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
    ]
    assert len(positional) == len(analyzer.inputs), "one input component per positional argument"
    for setting in analyzer.settings:
        assert setting.argument in parameters, f"{setting.argument} is not an analyze argument"
        assert setting.parse(setting.default) == setting.default
        if setting.kind == "number":
            assert setting.minimum <= setting.default <= setting.maximum
        default = parameters[setting.argument].default
        assert default == setting.default, f"{setting.argument}: analyze default differs"


@pytest.mark.parametrize("analyzer", ANALYZERS, ids=IDS)
def test_about_is_complete(analyzer: Analyzer):
    about = analyzer.about
    for name in (
        "task",
        "summary",
        "demonstrates",
        "architecture",
        "parameters",
        "download",
        "license",
        "limits",
        "limitations",
    ):
        assert getattr(about, name).strip(), f"About.{name} is empty"
    assert about.how, "About.how needs at least one step"
    assert analyzer.models and all("/" in model or model == "gpt2" for model in analyzer.models)
    assert all(url.startswith("https://") for _, url in about.links)


@pytest.mark.parametrize("analyzer", ANALYZERS, ids=IDS)
def test_samples_fill_every_input(analyzer: Analyzer):
    for sample in analyzer.samples:
        assert len(sample.values) == len(analyzer.inputs), sample.title
    if all(spec.kind in ("text", "table") for spec in analyzer.inputs):
        assert analyzer.samples, "text examples should offer at least one sample"


@pytest.mark.parametrize("analyzer", ANALYZERS, ids=IDS)
def test_module_declares_its_model_and_teaches(analyzer: Analyzer):
    module = import_module(analyzer.analyze.__module__)
    if hasattr(module, "MODEL_ID"):
        assert module.MODEL_ID in analyzer.models, "list the module's MODEL_ID in models"
    _, source = analyzer.source()
    comments = [line for line in source.splitlines() if line.strip().startswith("#")]
    assert len(comments) >= 3, "View code modules need teaching comments"
    assert '__name__ == "__main__"' in source, "every example must run from the command line"


@pytest.mark.parametrize("analyzer", ANALYZERS, ids=IDS)
def test_plot_outputs_declare_axes(analyzer: Analyzer):
    if analyzer.output in ("lineplot", "scatterplot"):
        assert analyzer.plot != ("x", "y", None), "set Analyzer.plot to the result's columns"


def test_lookup_and_search():
    assert get_analyzer(IDS[0]) is ANALYZERS[0]
    assert search("") == list(ANALYZERS)
    assert get_analyzer("text-sentiment") in search("sentiment distilbert")
