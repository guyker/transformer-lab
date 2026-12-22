---
id: K-001
kind: trap
title: "Never pad audio batches: padding changes this model's probabilities"
area: [Inference]
status: active
created: 2026-12-22
reviewed: 2026-12-22
cites:
  - path: core/audio.py
    symbol: chunk_batches
  - path: tests/test_examples.py
    symbol: test_examples_agree_with_overlap_and_report_progress
---

**Fact:** For `sanchit-gandhi/distilhubert-finetuned-gtzan`, padding a 20 s chunk to 30 s in a
batch changed its probabilities by up to 0.023 compared with running it alone, even with the
feature extractor's attention mask (`return_attention_mask=True`, `feat_extract_norm="group"`).
`chunk_batches` therefore groups only equal-length chunks; the short final chunk runs alone.

**Why it matters:** Padded batching makes results depend on batch composition and breaks the
guarantee that the pipeline and step-by-step examples agree with unbatched inference. Grouping
all chunks into one padded batch looks like a harmless speed-up but silently changes results.
