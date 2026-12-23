"""Catalog entries for the Video group."""

from __future__ import annotations

from app.spec import About, Analyzer, Input, Sample, Setting
from examples.video import action, zero_shot

GROUP = "Video"
VIDEO = Input("video", "Video clip")
SPAGHETTI = Sample(
    "Eating spaghetti",
    ("https://huggingface.co/datasets/nielsr/video-demo/resolve/main/eating_spaghetti.mp4",),
)
FRAME_LIMITS = (
    "frames are taken evenly from the whole clip, so in a long video they are seconds apart "
    "and short actions can be missed. Trim the video to the action (a few seconds) for best "
    "results. Frames are resized and centre-cropped to 224×224."
)

ANALYZERS = (
    Analyzer(
        "video-action",
        GROUP,
        "Action recognition / VideoMAE",
        "Name the action in a short clip from 400 Kinetics classes.",
        action.analyze,
        (VIDEO,),
        (
            Setting(
                "top_k",
                "Top-k labels",
                action.DEFAULT_TOP_K,
                "Actions to show.",
                1,
                action.MAX_TOP_K,
            ),
        ),
        "labels",
        (action.MODEL_ID,),
        About(
            task="video-classification",
            summary="Recognises what people are doing in a video, such as “eating spaghetti” "
            "or “playing guitar”.",
            demonstrates="Transformers over space and time: the clip is cut into tubelets "
            "(2 frames × 16×16 pixels) that are treated as tokens, so attention can follow "
            "motion across frames.",
            how=(
                f"Decode the video with PyAV and sample {action.NUM_FRAMES} evenly spaced frames.",
                "Resize, centre-crop and normalise each frame.",
                "Embed 1,568 tubelet tokens and run the 12-layer transformer encoder.",
                "Softmax the 400 Kinetics logits and keep the top-k actions.",
            ),
            architecture="VideoMAE-Base: a 12-layer ViT encoder over spatio-temporal tubelets, "
            "pre-trained by reconstructing masked tubelets and fine-tuned on Kinetics-400.",
            parameters="87 M",
            download="~350 MB",
            license="CC-BY-NC-4.0 (non-commercial use only)",
            limits=f"Exactly {action.NUM_FRAMES} frames per clip: {FRAME_LIMITS}",
            limitations="Only the 400 Kinetics actions, learned from YouTube clips; unusual "
            "viewpoints, several simultaneous actions or no action at all still get a label.",
            tips=(
                "Record a few seconds of yourself clapping or drinking and see the top label.",
                "Compare a short trimmed clip with the full video it was cut from.",
            ),
            links=(
                ("VideoMAE paper", "https://arxiv.org/abs/2203.12602"),
                ("Kinetics-400 classes", "https://github.com/google-deepmind/kinetics-i3d"),
            ),
        ),
        samples=(SPAGHETTI,),
        output_label="Action",
        keywords=("kinetics", "videomae", "action", "activity"),
    ),
    Analyzer(
        "video-zero-shot",
        GROUP,
        "Zero-shot video classification / X-CLIP",
        "Score a clip against your own comma-separated action labels.",
        zero_shot.analyze,
        (VIDEO,),
        (
            Setting(
                "labels",
                "Candidate labels",
                zero_shot.DEFAULT_LABELS,
                f"Comma-separated labels (2 to {zero_shot.MAX_LABELS}); scores compete across "
                "them.",
            ),
        ),
        "labels",
        (zero_shot.MODEL_ID,),
        About(
            task="video-classification",
            summary="Ranks any labels you write by how well they describe a video clip.",
            demonstrates="CLIP's shared text/image space extended to video: frames are encoded "
            "by a CLIP image encoder and mixed across time, and each label is embedded by a "
            "text encoder, so new classes need no retraining.",
            how=(
                "Decode the video with PyAV and sample "
                f"{zero_shot.NUM_FRAMES} evenly spaced frames.",
                "Encode each frame, then exchange information between frames (cross-frame "
                "attention).",
                "Encode each label with the text encoder (prompted by the video features).",
                "Softmax the video-label similarities across your labels.",
            ),
            architecture="X-CLIP (base, patch 32): a CLIP ViT-B/32 frame encoder with "
            "cross-frame communication, a multi-frame integration transformer and a CLIP text "
            "encoder, trained on Kinetics-400.",
            parameters="197 M",
            download="~790 MB",
            license="MIT",
            limits=f"Exactly {zero_shot.NUM_FRAMES} frames per clip: {FRAME_LIMITS} "
            f"Up to {zero_shot.MAX_LABELS} labels.",
            limitations="The softmax always picks a winner among your labels, even if none "
            "fits; add a catch-all label such as “something else”. Short, concrete action "
            "phrases work better than abstract ones.",
            tips=(
                "Add a very specific label (e.g. “eating spaghetti”) next to “eating” and see "
                "the score move.",
                "Use labels the Kinetics classifier does not have, such as “a messy meal”.",
            ),
            links=(
                ("X-CLIP paper", "https://arxiv.org/abs/2208.02816"),
                ("X-CLIP docs", "https://huggingface.co/docs/transformers/model_doc/xclip"),
            ),
        ),
        samples=(SPAGHETTI,),
        output_label="Labels",
        keywords=("xclip", "clip", "zero-shot", "custom labels", "action"),
    ),
)
