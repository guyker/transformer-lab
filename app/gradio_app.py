"""Gradio web UI. Run: ``uv run python -m app.gradio_app`` and open http://127.0.0.1:7860."""

from __future__ import annotations

import gradio as gr

from app.registry import ANALYZERS, get_analyzer
from core.audio import MIN_OVERLAP_HOP_SECONDS
from core.result import AnalysisResult
from examples import CHUNK_SECONDS

SEGMENT_HEADERS = ["start (s)", "end (s)", "top label", "score", "runners-up"]
DEFAULT_PROGRESS = gr.Progress()


def render(result: AnalysisResult) -> tuple[dict[str, float], list[list], str]:
    """Turn any AnalysisResult into (label scores, segment table rows, info markdown)."""
    scores = {p.label: p.score for p in result.overall}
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
    info = (
        f"**{result.characteristic}**: `{result.top.label}` ({result.top.score:.1%})  \n"
        f"model `{result.model_id}` on `{result.device}` | "
        f"{result.audio_seconds:.1f}s of audio, {len(result.segments)} segment(s), "
        f"analyzed in {result.elapsed_seconds:.2f}s"
    )
    return scores, rows, info


def run(
    audio_path: str | None,
    analyzer_name: str,
    top_k: int,
    overlap_seconds: float | None = 0.0,
    progress: gr.Progress = DEFAULT_PROGRESS,
):
    if not audio_path:
        raise gr.Error("Upload or record some audio first.")
    if overlap_seconds is None:
        raise gr.Error("Enter the chunk overlap in seconds.")

    def report_progress(completed: int, total: int) -> None:
        progress((completed, total), desc=f"Classified {completed} of {total} segments")

    progress(0, desc="Loading model and audio")
    try:
        result = get_analyzer(analyzer_name).analyze(
            audio_path,
            top_k=int(top_k),
            overlap_seconds=float(overlap_seconds),
            progress=report_progress,
        )
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    return render(result)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="transformers-ai: music characteristics") as demo:
        gr.Markdown(
            "# Music characteristics with Transformers\n"
            "Upload a WAV / FLAC / MP3 (or record), pick an example, press **Analyze**. "
            "Long files are split into ~30 s segments and averaged."
        )
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
                analyzer = gr.Dropdown(
                    [a.name for a in ANALYZERS], value=ANALYZERS[0].name, label="Example"
                )
                description = gr.Markdown(ANALYZERS[0].description)
                top_k = gr.Slider(1, 10, value=5, step=1, label="Top-k labels")
                overlap = gr.Number(
                    value=0,
                    minimum=0,
                    maximum=CHUNK_SECONDS - MIN_OVERLAP_HOP_SECONDS,
                    label="Chunk overlap (seconds)",
                )
                button = gr.Button("Analyze", variant="primary")
            with gr.Column():
                info = gr.Markdown()
                overall = gr.Label(label="Overall")
                segments = gr.Dataframe(headers=SEGMENT_HEADERS, label="Per segment")

        analyzer.change(lambda name: get_analyzer(name).description, analyzer, description)
        button.click(
            run,
            [audio, analyzer, top_k, overlap],
            [overall, segments, info],
            show_progress_on=overall,
        )
    return demo


if __name__ == "__main__":
    build_ui().launch()
