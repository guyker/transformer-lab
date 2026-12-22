"""Gradio web UI. Run: ``uv run python -m app.gradio_app`` and open http://127.0.0.1:7860."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import datetime
from queue import Empty, Queue
from threading import Thread

import gradio as gr

from app.registry import ANALYZERS, Analyzer, catalog_choices, get_analyzer
from core.result import AnalysisResult, ClassificationResult, TranscriptResult

SEGMENT_HEADERS = ["start (s)", "end (s)", "top label", "score", "runners-up"]
DEFAULT_PROGRESS = gr.Progress()
WAIT_WARNING_SECONDS = 15
logger = logging.getLogger(__name__)
WORKBENCH_CSS = """
.gradio-container { --body-background-fill: #eef2f4; --body-text-color: #172a38; }
.gradio-container.dark, .dark .gradio-container {
    --body-background-fill: #172a38; --body-text-color: #eef2f4;
}
.lab-catalog { border-inline-start: 2px solid #b9c9d0; padding-inline-start: 12px; }
.lab-run { background: #165d83 !important; color: white !important; }
"""


def render(
    result: AnalysisResult | ClassificationResult | TranscriptResult,
) -> tuple[dict[str, float] | str, list[list], str]:
    metadata = f"model `{result.model_id}` on `{result.device}`"
    if isinstance(result, TranscriptResult):
        status = "Transcription complete." if result.text else "No speech transcribed."
        return result.text, [], f"{status}  \n{metadata} | ran in {result.elapsed_seconds:.2f}s"

    scores = {p.label: p.score for p in result.overall}
    rows = [
        [
            round(s.start, 1),
            round(s.end, 1),
            s.predictions[0].label,
            f"{s.predictions[0].score:.1%}",
            ", ".join(f"{p.label} {p.score:.0%}" for p in s.predictions[1:3]),
        ]
        for s in (result.segments if isinstance(result, AnalysisResult) else ())
    ]
    duration = (
        f"{result.audio_seconds:.1f}s of audio, {len(result.segments)} segment(s) | "
        if isinstance(result, AnalysisResult)
        else ""
    )
    info = (
        f"**{result.characteristic}**: `{result.top.label}` ({result.top.score:.1%})  \n"
        f"{metadata} | "
        f"{duration}ran in {result.elapsed_seconds:.2f}s"
    )
    return scores, rows, info


def run(
    analyzer: Analyzer,
    source: str | None,
    values: list[float | None],
    progress: gr.Progress,
) -> tuple[dict[str, float] | str, list[list], str, dict[str, int | float]]:
    if not source or not source.strip():
        raise gr.Error(
            {
                "Audio": "Upload or record audio first.",
                "Text": "Enter text.",
                "Image": "Upload an image first.",
            }[analyzer.group]
        )

    def report_progress(completed: int, total: int) -> None:
        progress((completed, total), desc=f"Classified {completed} of {total} segments")

    try:
        arguments = {
            setting.argument: setting.parse(value)
            for setting, value in zip(analyzer.settings, values, strict=True)
        }
        progress(0, desc="Loading model and preparing input")
        if analyzer.output == "segments":
            result = analyzer.analyze(source, **arguments, progress=report_progress)
        else:
            result = analyzer.analyze(source, **arguments)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    scores, rows, info = render(result)
    # Warm runs can finish before a progress bar appears; identify the run that produced output.
    if analyzer.group == "Text":
        preview = " ".join(source.split())
        preview = preview if len(preview) <= 80 else f"{preview[:77]}..."
        info += f"  \ninput: “{preview}”"
    info += f"  \nfinished at {datetime.now():%H:%M:%S}"
    return scores, rows, info, arguments


def start_run(count: int) -> tuple[None, None, str, int]:
    count += 1
    return None, None, f"Run {count} started at {datetime.now():%H:%M:%S}.", count


def run_with_feedback(
    analyzer: Analyzer,
    source: str | None,
    values: list[float | None],
    count: int,
    progress: gr.Progress,
) -> Iterator[tuple]:
    events: Queue[tuple[str, object]] = Queue()

    def report_progress(value, **kwargs):
        events.put(("progress", (value, kwargs)))

    def execute():
        try:
            events.put(("result", run(analyzer, source, values, report_progress)))
        except gr.Error as error:
            events.put(("error", error.message))
        except Exception:
            logger.exception("Run %s failed for %s", count, analyzer.id)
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
            )
            continue
        if kind == "progress":
            value, kwargs = payload
            progress(value, **kwargs)
        elif kind == "error":
            yield None, None, f"**Run {count} failed:** {payload}", gr.skip()
            return
        else:
            scores, rows, details, used = payload
            yield scores, rows, f"{details}  \nrun {count}", used
            return


def build_experiment(analyzer: Analyzer) -> None:
    filename, source_code = analyzer.source()
    with gr.Row():
        with gr.Column(scale=3, min_width=280):
            gr.Markdown(f"## {analyzer.name}\n{analyzer.description}")
            if analyzer.group == "Audio":
                source = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
            elif analyzer.group == "Image":
                source = gr.Image(sources=["upload"], type="filepath", format="png", label="Image")
            else:
                source = gr.Textbox(
                    label="English text", lines=5, placeholder="Write or paste text"
                )
            settings = [
                gr.Number(
                    value=setting.default,
                    minimum=setting.minimum,
                    maximum=setting.maximum,
                    label=setting.label,
                    info=setting.help,
                )
                for setting in analyzer.settings
            ]
            with gr.Row():
                button = gr.Button("Run", variant="primary", elem_classes="lab-run")
                reset = gr.Button("Reset defaults", variant="secondary")
        with gr.Column(scale=4, min_width=300), gr.Tabs(selected="results"):
            with gr.Tab("Results", id="results"):
                if analyzer.output == "transcript":
                    overall = gr.Textbox(label="Transcript", interactive=False, lines=5)
                    info = gr.Markdown("Run this example to transcribe speech.")
                else:
                    overall = gr.Label(label="Overall")
                    info = gr.Markdown("Run this example to see predictions.")
                segments = gr.Dataframe(
                    headers=SEGMENT_HEADERS,
                    label="Per segment",
                    visible=analyzer.output == "segments",
                )
            with gr.Tab("View code", id="code"):
                gr.Markdown(f"The Python module used by this run: `{filename}`")
                gr.Code(source_code, language="python", interactive=False, lines=18, max_lines=24)
                arguments = gr.JSON(label="Settings used in the last successful run")

    run_count = gr.State(0)

    def run_selected(inputs, progress: gr.Progress = DEFAULT_PROGRESS):
        yield from run_with_feedback(
            analyzer,
            inputs[source],
            [inputs[setting] for setting in settings],
            inputs[run_count],
            progress,
        )

    # Clear the previous output first, so even a run that finishes in milliseconds is visible.
    button.click(
        start_run,
        inputs=run_count,
        outputs=[overall, segments, info, run_count],
        queue=False,
        show_progress="hidden",
    ).then(
        run_selected,
        inputs={source, run_count, *settings},
        outputs=[overall, segments, info, arguments],
        show_progress_on=overall,
    )
    reset.click(
        fn=lambda: [setting.default for setting in analyzer.settings],
        outputs=settings,
        queue=False,
        show_progress="hidden",
    )


def build_ui() -> gr.Blocks:
    groups = list(dict.fromkeys(analyzer.group for analyzer in ANALYZERS))
    initial_choices = catalog_choices(groups[0])
    with gr.Blocks(title="Transformer Lab") as demo:
        gr.Markdown("# Transformer Lab\nChoose an example, tune its settings, and run it.")
        with gr.Row():
            with gr.Column(scale=1, min_width=200, elem_classes="lab-catalog"):
                group = gr.Radio(groups, value=groups[0], label="Group", interactive=True)
                selected = gr.Radio(
                    initial_choices, value=initial_choices[0][1], label="Examples", interactive=True
                )
            with gr.Column(scale=5, min_width=320):

                @gr.render(inputs=selected)
                def workbench(analyzer_id: str | None):
                    if analyzer_id is not None:
                        build_experiment(get_analyzer(analyzer_id))

        def filter_catalog(group_name: str):
            choices = catalog_choices(group_name)
            return gr.update(choices=choices, value=choices[0][1] if choices else None)

        group.change(filter_catalog, group, selected, queue=False, show_progress="hidden")
    return demo


if __name__ == "__main__":
    build_ui().launch(css=WORKBENCH_CSS)
