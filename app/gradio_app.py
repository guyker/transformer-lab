"""Gradio web UI. Run: ``uv run python -m app.gradio_app`` and open http://127.0.0.1:7860.

The UI is generated from the catalog (``app.catalog``): every example declares its inputs,
settings, output kind, model metadata and samples, and this module turns those into components.
"""

from __future__ import annotations

import csv
import io
import logging
import re
from collections.abc import Iterator
from datetime import datetime
from queue import Empty, Queue
from threading import Thread
from typing import Any

import gradio as gr
import pandas as pd

from app import samples
from app.registry import ANALYZERS, GROUPS, Analyzer, Input, Setting, get_analyzer, search
from core.result import (
    AnalysisResult,
    AnnotatedImageResult,
    AudioResult,
    ClassificationResult,
    GalleryResult,
    HighlightResult,
    ImageResult,
    PlotResult,
    TableResult,
    TextResult,
)

LOG = logging.getLogger(__name__)
SEGMENT_HEADERS = ["start (s)", "end (s)", "top label", "score", "runners-up"]
HISTORY_HEADERS = ["run", "finished", "input", "result", "settings"]
HISTORY_LIMIT = 20
DEFAULT_PROGRESS = gr.Progress()
WAIT_WARNING_SECONDS = 15
GROUP_COLORS = {
    "Audio": "#7b4fd6",
    "Text": "#0e7c7b",
    "Image": "#b8770c",
    "Language": "#2f6fde",
    "Generation": "#c2417a",
    "Vision + language": "#4e8a2e",
    "Video": "#5c6bc0",
    "Code": "#46555f",
    "Science": "#2e8b57",
    "Under the hood": "#8d6e63",
}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


WORKBENCH_CSS = """
.gradio-container {
    --lab-surface: #f3f5f7; --lab-ink: #1b2430; --lab-rule: #d5dce3; --lab-action: #1f5fbf;
    --body-background-fill: var(--lab-surface); --body-text-color: var(--lab-ink);
    max-width: 1500px !important;
}
.dark .gradio-container {
    --lab-surface: #141a21; --lab-ink: #e6ebf0; --lab-rule: #2c3640; --lab-action: #6c9cf0;
}
.lab-run { background: var(--lab-action) !important; color: #fff !important; }
.lab-group { border-inline-start: 3px solid var(--lab-marker, var(--lab-rule)) !important; }
.lab-meta { border-block: 1px solid var(--lab-rule); padding-block: 6px; }
.lab-meta p { margin: 0; }
.lab-meta strong { font-weight: 600; margin-inline-end: 4px; }
.lab-meta code { margin-inline-end: 14px; }
.lab-title h2 { margin-block: 0 2px; }
.lab-title p { margin-block: 0; }
.lab-crumb { color: var(--lab-marker); font-weight: 600; }
.lab-card { border: 1px solid var(--lab-rule); border-inline-start: 3px solid var(--lab-marker);
    border-radius: 6px; padding: 10px 12px; }
.lab-samples button { white-space: normal; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
""" + "\n".join(
    f".lab-g-{slug(group)} {{ --lab-marker: {color}; }}" for group, color in GROUP_COLORS.items()
)

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "Consolas", "monospace"],
    radius_size=gr.themes.sizes.radius_sm,
)


# ----------------------------------------------------------------------------------------------
# Rendering results
# ----------------------------------------------------------------------------------------------


def render(result: object) -> tuple[Any, list[list], str]:
    """Turn any result into (main output value, segment rows, details markdown)."""
    model = getattr(result, "model_id", "")
    device = getattr(result, "device", "")
    elapsed = getattr(result, "elapsed_seconds", 0.0)
    meta = f"model `{model}` on `{device}` | ran in {elapsed:.2f}s"
    summary = getattr(result, "summary", "")
    rows: list[list] = []

    if isinstance(result, (AnalysisResult, ClassificationResult)):
        value: Any = {p.label: p.score for p in result.overall}
        headline = f"**{result.characteristic}**: `{result.top.label}` ({result.top.score:.1%})"
        if isinstance(result, AnalysisResult):
            rows = [
                [
                    round(s.start, 1),
                    round(s.end, 1),
                    s.predictions[0].label,
                    f"{s.predictions[0].score:.1%}",
                    ", ".join(f"{p.label} {p.score:.0%}" for p in s.predictions[1:3]),
                ]
                for s in result.segments
            ]
            meta = (
                f"model `{model}` on `{device}` | {result.audio_seconds:.1f}s of audio, "
                f"{len(result.segments)} segment(s) | ran in {elapsed:.2f}s"
            )
        return value, rows, f"{headline}  \n{meta}"
    if isinstance(result, TextResult):
        value = result.text
        headline = "Done." if result.text else "No text produced."
    elif isinstance(result, HighlightResult):
        value = result.spans
        found = sum(1 for _, label in result.spans if label)
        headline = f"{found} highlighted span(s)."
    elif isinstance(result, AnnotatedImageResult):
        value = (result.image, result.annotations)
        headline = f"{len(result.annotations)} region(s)."
    elif isinstance(result, ImageResult):
        value = result.image
        headline = "Image ready."
    elif isinstance(result, AudioResult):
        value = (result.sampling_rate, result.waveform)
        seconds = len(result.waveform) / result.sampling_rate
        headline = f"{seconds:.1f}s of audio at {result.sampling_rate} Hz."
    elif isinstance(result, TableResult):
        value = pd.DataFrame(result.rows, columns=result.headers)
        headline = f"{len(result.rows)} row(s)."
    elif isinstance(result, GalleryResult):
        value = result.items
        headline = f"{len(result.items)} image(s)."
    elif isinstance(result, PlotResult):
        value = pd.DataFrame(result.rows)
        headline = f"{len(result.rows)} point(s)."
    else:
        raise TypeError(f"Unsupported result type: {type(result).__name__}")
    details = "  \n".join(filter(None, [headline, summary, meta]))
    return value, rows, details


def headline_text(result: object) -> str:
    """A short, plain description of a result for the History table."""
    if isinstance(result, (AnalysisResult, ClassificationResult)):
        return f"{result.top.label} ({result.top.score:.1%})"
    if isinstance(result, TextResult):
        return preview(result.text, 60) or "(no text)"
    if isinstance(result, HighlightResult):
        labelled = [f"{text.strip()} ({label})" for text, label in result.spans if label]
        return preview(", ".join(labelled), 60) or "(nothing highlighted)"
    return preview(getattr(result, "summary", "") or type(result).__name__, 60)


def preview(text: str, limit: int = 80) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else f"{text[: limit - 3]}..."


# ----------------------------------------------------------------------------------------------
# Running an example
# ----------------------------------------------------------------------------------------------

MISSING_INPUT = {
    "text": "Enter text in “{label}”.",
    "audio": "Upload or record audio first.",
    "image": "Upload an image first.",
    "images": "Upload at least one image.",
    "video": "Upload a video first.",
    "table": "Fill in the table first.",
}


def check_input(spec: Input, value: Any) -> Any:
    if spec.kind == "table":
        frame = value if isinstance(value, pd.DataFrame) else pd.DataFrame(value or [])
        frame = frame.fillna("").astype(str)
        frame = frame[(frame != "").any(axis=1)]
        if frame.empty:
            raise gr.Error(MISSING_INPUT["table"])
        return frame.reset_index(drop=True)
    if spec.kind == "images":
        paths = [getattr(item, "name", item) for item in (value or [])]
        if not paths:
            raise gr.Error(MISSING_INPUT["images"])
        return paths
    if value is None or (isinstance(value, str) and not value.strip()):
        raise gr.Error(MISSING_INPUT[spec.kind].format(label=spec.label))
    return value


def run(
    analyzer: Analyzer,
    sources: list[Any],
    values: list[Any],
    progress: gr.Progress,
) -> tuple[Any, list[list], str, dict[str, Any], object]:
    """Validate inputs and settings, run the example, and render its result."""
    inputs = [
        check_input(spec, value) for spec, value in zip(analyzer.inputs, sources, strict=True)
    ]

    def report_progress(completed: int, total: int) -> None:
        progress((completed, total), desc=f"Processed {completed} of {total} segments")

    try:
        arguments = {
            setting.argument: setting.parse(value)
            for setting, value in zip(analyzer.settings, values, strict=True)
        }
        progress(0, desc="Loading model and preparing input")
        if analyzer.output == "segments":
            result = analyzer.analyze(*inputs, **arguments, progress=report_progress)
        else:
            result = analyzer.analyze(*inputs, **arguments)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    value, rows, details = render(result)
    # Fast repeat runs finish before a progress bar appears; identify the run that produced output.
    text_inputs = [
        v for spec, v in zip(analyzer.inputs, inputs, strict=True) if spec.kind == "text"
    ]
    if text_inputs:
        details += f"  \ninput: “{preview(text_inputs[0])}”"
    details += f"  \nfinished at {datetime.now():%H:%M:%S}"
    return value, rows, details, arguments, result


def start_run(count: int) -> tuple[None, None, str, int]:
    count += 1
    return None, None, f"Run {count} started at {datetime.now():%H:%M:%S}.", count


def run_with_feedback(
    analyzer: Analyzer,
    sources: list[Any],
    values: list[Any],
    count: int,
    progress: gr.Progress,
) -> Iterator[tuple[Any, Any, str, Any, object | None]]:
    """Run in a worker thread; warn when it is slow, and keep errors visible in the results.

    Yields (main value, segment rows, details, settings used, result or None).
    """
    events: Queue[tuple[str, object]] = Queue()

    def report_progress(value, **kwargs):
        events.put(("progress", (value, kwargs)))

    def execute():
        try:
            events.put(("result", run(analyzer, sources, values, report_progress)))
        except gr.Error as error:
            events.put(("error", error.message))
        except Exception:
            LOG.exception("Run %s failed for %s", count, analyzer.id)
            events.put(("error", "Unexpected error. Check the app terminal for details."))

    Thread(target=execute, daemon=True).start()
    while True:
        try:
            kind, payload = events.get(timeout=WAIT_WARNING_SECONDS)
        except Empty:
            yield (
                gr.skip(),
                gr.skip(),
                f"Run {count} is still working. The first run may download a model; "
                "a slow connection or device can also cause a long wait. "
                "Check the app terminal for details; avoid starting the same run again.",
                gr.skip(),
                None,
            )
            continue
        if kind == "progress":
            value, kwargs = payload  # type: ignore[misc]
            progress(value, **kwargs)
        elif kind == "error":
            yield None, None, f"**Run {count} failed:** {payload}", gr.skip(), None
            return
        else:
            value, rows, details, used, result = payload  # type: ignore[misc]
            yield value, rows, f"{details}  \nrun {count}", used, result
            return


def input_summary(analyzer: Analyzer, sources: list[Any]) -> str:
    parts = []
    for spec, value in zip(analyzer.inputs, sources, strict=True):
        if spec.kind == "text":
            parts.append(preview(value or "", 40))
        elif spec.kind == "images":
            parts.append(f"{len(value or [])} image(s)")
        elif spec.kind == "table":
            parts.append("table")
        else:
            name = str(getattr(value, "name", value) or "").replace("\\", "/").rsplit("/", 1)[-1]
            parts.append(preview(name, 40))
    return " | ".join(parts)


# ----------------------------------------------------------------------------------------------
# Building components from the catalog
# ----------------------------------------------------------------------------------------------


def input_component(spec: Input) -> gr.components.Component:
    if spec.kind == "text":
        return gr.Textbox(label=spec.label, lines=spec.lines, placeholder=spec.placeholder)
    if spec.kind == "audio":
        return gr.Audio(sources=["upload", "microphone"], type="filepath", label=spec.label)
    if spec.kind == "image":
        return gr.Image(sources=["upload", "clipboard"], type="filepath", label=spec.label)
    if spec.kind == "images":
        return gr.File(
            file_count="multiple", file_types=["image"], type="filepath", label=spec.label
        )
    if spec.kind == "video":
        return gr.Video(sources=["upload"], label=spec.label)
    if spec.kind == "table":
        return gr.Dataframe(
            headers=list(spec.headers),
            label=spec.label,
            interactive=True,
            col_count=(len(spec.headers), "fixed"),
            row_count=(4, "dynamic"),
        )
    raise ValueError(f"Unknown input kind: {spec.kind}")


def setting_component(setting: Setting) -> gr.components.Component:
    if setting.kind == "toggle":
        return gr.Checkbox(value=setting.default, label=setting.label, info=setting.help)
    if setting.kind == "choice":
        return gr.Dropdown(
            list(setting.choices), value=setting.default, label=setting.label, info=setting.help
        )
    if setting.kind == "text":
        return gr.Textbox(value=setting.default, label=setting.label, info=setting.help, lines=1)
    step = setting.step or (1 if isinstance(setting.default, int) else None)
    return gr.Slider(
        minimum=setting.minimum,
        maximum=setting.maximum,
        value=setting.default,
        step=step,
        label=setting.label,
        info=setting.help,
    )


def output_component(analyzer: Analyzer) -> gr.components.Component:
    label = analyzer.output_label
    kind = analyzer.output
    if kind in ("labels", "segments"):
        return gr.Label(label=label)
    if kind == "text":
        return gr.Textbox(label=label, interactive=False, lines=6)
    if kind == "highlight":
        return gr.HighlightedText(label=label, combine_adjacent=False, show_legend=True)
    if kind == "image":
        return gr.Image(label=label, interactive=False)
    if kind == "annotated":
        return gr.AnnotatedImage(label=label, show_legend=True)
    if kind == "audio":
        return gr.Audio(label=label, interactive=False, type="numpy")
    if kind == "table":
        return gr.Dataframe(label=label, interactive=False, wrap=True)
    if kind == "gallery":
        return gr.Gallery(label=label, columns=3, object_fit="contain", height="auto")
    if kind in ("lineplot", "scatterplot"):
        plot = gr.LinePlot if kind == "lineplot" else gr.ScatterPlot
        x, y, series = analyzer.plot
        return plot(label=label, x=x, y=y, color=series, height=380)
    raise ValueError(f"Unknown output kind: {kind}")


def sample_values(analyzer: Analyzer, values: tuple[str, ...]) -> Any:
    """Turn a sample's strings into component values; URLs are downloaded on first use."""
    resolved: list[Any] = []
    for spec, value in zip(analyzer.inputs, values, strict=True):
        if spec.kind == "table":
            rows = list(csv.reader(io.StringIO(value.strip())))
            resolved.append(pd.DataFrame(rows[1:], columns=rows[0]))
        elif spec.kind == "images":
            resolved.append([samples.fetch(url) for url in value.split()])
        elif spec.kind != "text" and value.startswith(("http://", "https://")):
            try:
                resolved.append(samples.fetch(value))
            except OSError as error:
                raise gr.Error(f"Could not download the sample: {error}") from error
        else:
            resolved.append(value)
    # Gradio treats a list returned to a single output as that output's value, so unwrap it.
    return resolved[0] if len(resolved) == 1 else resolved


def about_markdown(analyzer: Analyzer) -> str:
    about = analyzer.about
    model_links = ", ".join(
        f"[{model}](https://huggingface.co/{model})" for model in analyzer.models
    )
    lines = [
        "### What it does",
        about.summary,
        "### What it demonstrates",
        about.demonstrates,
        "### How it works",
        *(f"{number}. {step}" for number, step in enumerate(about.how, start=1)),
        "### Model",
        "| Property | Value |",
        "|---|---|",
        f"| Checkpoint | {model_links} |",
        f"| Task | [{about.task}](https://huggingface.co/tasks/{about.task}) |",
        f"| Architecture | {about.architecture} |",
        f"| Parameters | {about.parameters} |",
        f"| First-run download | {about.download} |",
        f"| License | {about.license} |",
        "### Settings",
    ]
    if analyzer.settings:
        lines += ["| Setting | Default | Range | What it changes |", "|---|---|---|---|"]
        lines += [
            f"| {s.label}{' (advanced)' if s.advanced else ''} | `{s.default}` | {s.range_text} "
            f"| {s.help} |"
            for s in analyzer.settings
        ]
    else:
        lines.append("This example has no settings.")
    lines += ["### Inputs and limits", about.limits, "### Known limitations", about.limitations]
    if about.tips:
        lines += ["### Things to try", *(f"- {tip}" for tip in about.tips)]
    lines += [
        "### Learn more",
        *(f"- [Model card: {model}](https://huggingface.co/{model})" for model in analyzer.models),
        f"- [Hugging Face task guide: {about.task}](https://huggingface.co/tasks/{about.task})",
        *(f"- [{title}]({url})" for title, url in about.links),
    ]
    return "\n".join(lines)


def meta_markdown(analyzer: Analyzer) -> str:
    models = " ".join(f"[`{m}`](https://huggingface.co/{m})" for m in analyzer.models)
    about = analyzer.about
    return (
        f"**Task** `{about.task}` **Model** {models} &nbsp; **Size** `{about.parameters}` "
        f"**Download** `{about.download}`"
    )


def build_experiment(analyzer: Analyzer) -> None:
    filename, source_code = analyzer.source()
    group_class = f"lab-g-{slug(analyzer.group)}"
    with gr.Column(elem_classes=group_class):
        with gr.Row():
            gr.Markdown(
                f"<span class='lab-crumb'>{analyzer.group}</span>\n\n## {analyzer.name}\n"
                f"{analyzer.description}",
                elem_classes="lab-title",
            )
            copy_link = gr.Button(
                "Copy link", size="sm", variant="secondary", scale=0, min_width=110
            )
        gr.Markdown(meta_markdown(analyzer), elem_classes="lab-meta")

    with gr.Row():
        with gr.Column(scale=4, min_width=300):
            sources = [input_component(spec) for spec in analyzer.inputs]
            if analyzer.samples:
                with gr.Row(elem_classes="lab-samples"):
                    gr.Markdown("Try:", container=False)
                    sample_buttons = [
                        (gr.Button(sample.title, size="sm", variant="secondary"), sample)
                        for sample in analyzer.samples
                    ]
            else:
                sample_buttons = []
            basic = [s for s in analyzer.settings if not s.advanced]
            advanced = [s for s in analyzer.settings if s.advanced]
            controls: dict[str, gr.components.Component] = {}
            for setting in basic:
                controls[setting.argument] = setting_component(setting)
            if advanced:
                with gr.Accordion(f"Advanced settings ({len(advanced)})", open=False):
                    for setting in advanced:
                        controls[setting.argument] = setting_component(setting)
            settings = [controls[s.argument] for s in analyzer.settings]
            with gr.Row():
                button = gr.Button("Run", variant="primary", elem_classes="lab-run")
                reset = gr.Button("Reset defaults", variant="secondary")

        with gr.Column(scale=5, min_width=320), gr.Tabs(selected="results"):
            with gr.Tab("Results", id="results"):
                main = output_component(analyzer)
                info = gr.Markdown("Run this example to see its output.")
                segments = gr.Dataframe(
                    headers=SEGMENT_HEADERS,
                    label="Per segment",
                    visible=analyzer.output == "segments",
                )
            with gr.Tab("About", id="about"):
                gr.Markdown(about_markdown(analyzer))
            with gr.Tab("Code", id="code"):
                gr.Markdown(f"The Python module that runs this example: `{filename}`")
                gr.Code(source_code, language="python", interactive=False, lines=20, max_lines=30)
                arguments = gr.JSON(label="Settings used in the last successful run")
            with gr.Tab("History", id="history"):
                gr.Markdown(
                    f"The last {HISTORY_LIMIT} successful runs of this example. History is kept "
                    "for this browser tab and clears when the page reloads."
                )
                history_table = gr.Dataframe(
                    headers=HISTORY_HEADERS, interactive=False, wrap=True, label="Runs"
                )

    run_count = gr.State(0)
    history = gr.State([])

    def run_selected(inputs, progress: gr.Progress = DEFAULT_PROGRESS):
        values = [inputs[component] for component in sources]
        count = inputs[run_count]
        for value, rows, details, used, result in run_with_feedback(
            analyzer, values, [inputs[component] for component in settings], count, progress
        ):
            if result is None:
                yield value, rows, details, used, gr.skip(), gr.skip()
                continue
            record = [
                count,
                datetime.now().strftime("%H:%M:%S"),
                input_summary(analyzer, values),
                headline_text(result),
                ", ".join(f"{key}={val}" for key, val in used.items()),
            ]
            runs = [record, *inputs[history]][:HISTORY_LIMIT]
            yield value, rows, details, used, runs, pd.DataFrame(runs, columns=HISTORY_HEADERS)

    # Clear the previous output first, so even a run that finishes in milliseconds is visible.
    button.click(
        start_run,
        inputs=run_count,
        outputs=[main, segments, info, run_count],
        queue=False,
        show_progress="hidden",
    ).then(
        run_selected,
        inputs={run_count, history, *sources, *settings},
        outputs=[main, segments, info, arguments, history, history_table],
        show_progress_on=main,
    )
    reset.click(
        fn=lambda: [setting.default for setting in analyzer.settings],
        outputs=settings,
        queue=False,
        show_progress="hidden",
    )
    for sample_button, sample in sample_buttons:
        sample_button.click(
            lambda values=sample.values: sample_values(analyzer, values),
            outputs=sources,
            show_progress_on=sources[0],  # one progress indicator (K-002)
        )
    copy_link.click(
        None,
        js=f"""() => {{
            const url = new URL(window.location.href);
            url.searchParams.set('example', '{analyzer.id}');
            navigator.clipboard.writeText(url.toString());
        }}""",
    )


# ----------------------------------------------------------------------------------------------
# Catalog navigation and the overview page
# ----------------------------------------------------------------------------------------------

URL_JS = """(value) => {
    const url = new URL(window.location.href);
    if (value) { url.searchParams.set('example', value); }
    else { url.searchParams.delete('example'); }
    window.history.replaceState(null, '', url);
    return value;
}"""


def build_overview(select: Any, outputs: list[gr.components.Component]) -> None:
    groups = [group for group in GROUPS if any(a.group == group for a in ANALYZERS)]
    gr.Markdown(
        "## Choose an example\n"
        f"{len(ANALYZERS)} runnable Hugging Face examples in {len(groups)} groups. Each one lets "
        "you change its settings, see the Python that runs, and read what the model does."
    )
    for start in range(0, len(groups), 3):
        with gr.Row(equal_height=True):
            for group in groups[start : start + 3]:
                members = [a for a in ANALYZERS if a.group == group]
                with gr.Column(min_width=260, elem_classes=["lab-card", f"lab-g-{slug(group)}"]):
                    gr.Markdown(f"### {group}\n{GROUPS[group]}")
                    for analyzer in members:
                        gr.Button(analyzer.name, size="sm", variant="secondary").click(
                            lambda analyzer_id=analyzer.id: select(analyzer_id),
                            outputs=outputs,
                            js=f"() => ({URL_JS})('{analyzer.id}')",
                        )


def build_ui() -> gr.Blocks:
    groups = [group for group in GROUPS if any(a.group == group for a in ANALYZERS)]
    with gr.Blocks(title="Transformer Lab") as demo:
        selected = gr.State(None)
        with gr.Sidebar(width=300, open=True):
            gr.Markdown("## Transformer Lab")
            query = gr.Textbox(
                placeholder="Search name, task or model",
                show_label=False,
                container=False,
            )
            overview = gr.Button("Overview", size="sm", variant="secondary")
            accordions: dict[str, gr.Accordion] = {}
            radios: dict[str, gr.Radio] = {}
            for group in groups:
                members = [(a.name, a.id) for a in ANALYZERS if a.group == group]
                with gr.Accordion(
                    f"{group} ({len(members)})",
                    open=False,
                    elem_classes=["lab-group", f"lab-g-{slug(group)}"],
                ) as accordion:
                    radios[group] = gr.Radio(members, value=None, show_label=False, container=False)
                accordions[group] = accordion

        outputs = [selected, *radios.values(), *accordions.values()]

        def select(analyzer_id: str | None):
            group = get_analyzer(analyzer_id).group if analyzer_id else None
            return [
                analyzer_id,
                *(gr.update(value=analyzer_id if g == group else None) for g in radios),
                *(gr.update(open=True) if g == group else gr.update() for g in accordions),
            ]

        for radio in radios.values():
            radio.input(select, inputs=radio, outputs=outputs, js=URL_JS)
        overview.click(lambda: select(None), outputs=outputs, js=f"() => ({URL_JS})(null)")

        def filter_catalog(text: str):
            matches = {a.id for a in search(text)} if text.strip() else None
            radio_updates, accordion_updates = [], []
            for group in radios:
                members = [
                    (a.name, a.id)
                    for a in ANALYZERS
                    if a.group == group and (matches is None or a.id in matches)
                ]
                radio_updates.append(gr.update(choices=members))
                accordion_updates.append(
                    gr.update(
                        visible=bool(members),
                        open=bool(matches) and bool(members),
                        label=f"{group} ({len(members)})",
                    )
                )
            return [*radio_updates, *accordion_updates]

        query.change(
            filter_catalog,
            inputs=query,
            outputs=[*radios.values(), *accordions.values()],
            queue=False,
            show_progress="hidden",
        )

        @gr.render(inputs=selected)
        def workbench(analyzer_id: str | None):
            if analyzer_id is None:
                build_overview(select, outputs)
            else:
                build_experiment(get_analyzer(analyzer_id))

        def open_from_link(request: gr.Request):
            requested = (request.query_params or {}).get("example") if request else None
            if requested and requested not in {a.id for a in ANALYZERS}:
                gr.Warning(f"Unknown example “{requested}”; showing the overview.")
                requested = None
            return select(requested)

        demo.load(open_from_link, outputs=outputs, queue=False, show_progress="hidden")
    return demo


if __name__ == "__main__":
    # Samples are cached under HF_HOME, which may be outside the repository and temp folders
    # that Gradio serves by default.
    build_ui().launch(css=WORKBENCH_CSS, theme=THEME, allowed_paths=[str(samples.cache_dir())])
