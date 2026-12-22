---
id: K-002
kind: trap
title: "Gradio shows one progress bar per output unless show_progress_on is set"
area: [UI]
status: active
created: 2026-12-22
reviewed: 2026-12-22
cites:
  - path: app/gradio_app.py
    symbol: build_ui
  - path: tests/test_inference.py
    symbol: test_analyze_displays_progress_on_only_one_output
---

**Fact:** Gradio (6.x) draws `gr.Progress` updates on every output of an event unless
`show_progress_on` is set. The **Analyze** event has three outputs (overall label, segment
table, summary), so users saw two or three identical progress bars. `build_ui` passes
`show_progress_on=overall`.

**Why it matters:** Adding an output to the event, or removing `show_progress_on`, brings the
duplicate bars back. Keep progress on one output.
