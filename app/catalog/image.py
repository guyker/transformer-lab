"""Catalog entries for the Image group."""

from __future__ import annotations

from app.spec import About, Analyzer, Input, Sample, Setting
from examples.image import (
    age,
    depth,
    face_expression,
    object_detection,
    open_vocab_detection,
    resnet,
    segmentation,
    super_resolution,
    vit,
    zero_shot,
)

IMAGE = Input("image", "Image")
CATS = Sample("Two cats", ("http://images.cocodataset.org/val2017/000000039769.jpg",))
PARROTS = Sample(
    "Parrots",
    (
        "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/parrots.png",
    ),
)
AIRPORT = Sample(
    "Airport apron",
    ("https://huggingface.co/datasets/mishig/sample_images/resolve/main/airport.jpg",),
)
IMAGENET_LINKS = (("ImageNet classes", "https://huggingface.co/datasets/ILSVRC/imagenet-1k"),)


def top_k(default: int, maximum: int) -> Setting:
    return Setting("top_k", "Top-k labels", default, "Image categories to show.", 1, maximum)


ANALYZERS = (
    Analyzer(
        "image-vit",
        "Image",
        "Image classification / ViT",
        "Predict ImageNet categories with a Vision Transformer.",
        vit.analyze,
        (IMAGE,),
        (top_k(vit.DEFAULT_TOP_K, vit.MAX_TOP_K),),
        "labels",
        (vit.MODEL_ID,),
        About(
            task="image-classification",
            summary="Names the main object in a photo, from 1,000 ImageNet categories.",
            demonstrates="Transformers beyond text: the image is cut into 16×16 patches that are "
            "treated exactly like word tokens.",
            how=(
                "Resize the image to 224×224 and normalise its pixels.",
                "Split it into 196 patches of 16×16 and embed each one as a token.",
                "Run the transformer encoder and classify the [CLS] token.",
            ),
            architecture="ViT-Base/16: a 12-layer transformer encoder over image patches.",
            parameters="86 M",
            download="~350 MB",
            license="Apache-2.0",
            limits="Any size; resized to 224×224, so small details are lost.",
            limitations="Only the 1,000 ImageNet classes; scenes with several objects get split "
            "scores.",
            tips=("Run the same photo through ResNet-50 and compare the top labels.",),
            links=(("ViT paper", "https://arxiv.org/abs/2010.11929"), *IMAGENET_LINKS),
        ),
        samples=(CATS, PARROTS),
        output_label="Category",
        keywords=("vision transformer", "imagenet"),
    ),
    Analyzer(
        "image-resnet",
        "Image",
        "Image classification / ResNet-50",
        "A convolutional baseline for ViT, written out step by step.",
        resnet.analyze,
        (IMAGE,),
        (top_k(resnet.DEFAULT_TOP_K, resnet.MAX_TOP_K),),
        "labels",
        (resnet.MODEL_ID,),
        About(
            task="image-classification",
            summary="Names the main object in a photo with a classic convolutional network.",
            demonstrates="The baseline transformers replaced: comparing it with ViT shows that "
            "both architectures reach similar answers by different routes.",
            how=(
                "Preprocess the image into a (1, 3, 224, 224) tensor.",
                "Run ResNet-50 to get 1,000 logits.",
                "Softmax over all classes, then keep the top-k.",
            ),
            architecture="ResNet-50: 50 convolutional layers with residual connections. Not a "
            "transformer; included for comparison.",
            parameters="26 M",
            download="~100 MB",
            license="Apache-2.0",
            limits="Any size; resized and centre-cropped to 224×224.",
            limitations="Only the 1,000 ImageNet classes.",
            tips=("Compare the confidence of ViT and ResNet-50 on the parrots sample.",),
            links=(("ResNet paper", "https://arxiv.org/abs/1512.03385"), *IMAGENET_LINKS),
        ),
        samples=(CATS, PARROTS),
        output_label="Category",
        keywords=("cnn", "convolution", "imagenet"),
    ),
    Analyzer(
        "image-face-expression",
        "Image",
        "Facial expression / ViT",
        "Recognise seven expressions (happy, sad, angry...) on a cropped face.",
        face_expression.analyze,
        (Input("image", "Face (cropped)"),),
        (
            Setting(
                "top_k",
                "Top-k expressions",
                face_expression.DEFAULT_TOP_K,
                "Expressions to show.",
                1,
                face_expression.MAX_TOP_K,
            ),
        ),
        "labels",
        (face_expression.MODEL_ID,),
        About(
            task="image-classification",
            summary="Scores a face photo for seven expressions: angry, disgust, fear, happy, "
            "neutral, sad and surprise.",
            demonstrates="Fine-tuning: a ViT pre-trained on ImageNet-21k is given a new 7-way "
            "head and retrained on face crops, reusing everything it learned about images.",
            how=(
                "Resize the face to 224×224 and normalise its pixels.",
                "Split it into 196 patches of 16×16 and run the ViT encoder.",
                "Feed the [CLS] token to a 7-class head; softmax over all seven expressions.",
                "Keep the top-k.",
            ),
            architecture="ViT-Base/16 encoder (12 layers) with a linear classification head, "
            "fine-tuned from google/vit-base-patch16-224-in21k.",
            parameters="86 M",
            download="~330 MB",
            license="Apache-2.0",
            limits="Expects one tightly cropped, roughly frontal face. A whole photo is squashed "
            "to 224×224, so a small face becomes a few patches and the result is unreliable.",
            limitations="Trained on FER2013 (small 48×48 grayscale web faces, ~71% test "
            "accuracy); posed or exaggerated expressions work best. An expression is not a "
            "feeling, and accuracy varies across ages, skin tones and cultures.",
            tips=(
                "Crop the same photo tighter around the face and compare the scores.",
                "Disgust is the rarest FER2013 class, so it is predicted least often.",
            ),
            links=(
                ("ViT paper", "https://arxiv.org/abs/2010.11929"),
                ("FER2013 dataset", "https://www.kaggle.com/datasets/msambare/fer2013"),
            ),
        ),
        output_label="Expression",
        keywords=("emotion", "face", "fer2013", "facial expression recognition"),
    ),
    Analyzer(
        "image-age",
        "Image",
        "Age range / ViT",
        "Guess a person's age range from a cropped face.",
        age.analyze,
        (Input("image", "Face (cropped)"),),
        (
            Setting(
                "top_k",
                "Top-k age ranges",
                age.DEFAULT_TOP_K,
                "Age ranges to show.",
                1,
                age.MAX_TOP_K,
            ),
        ),  # fmt: skip
        "labels",
        (age.MODEL_ID,),
        About(
            task="image-classification",
            summary="Estimates which of nine age ranges (0-2, 3-9, 10-19 ... more than 70) a "
            "face belongs to.",
            demonstrates="Turning a continuous quantity into classes: the transformer predicts "
            "a probability for each age bucket instead of a single number.",
            how=(
                "Resize the face to 224×224 and normalise its pixels.",
                "Run the ViT encoder over 196 patch tokens.",
                "Classify the [CLS] token into nine age ranges; softmax, then keep the top-k.",
            ),
            architecture="ViT-Base/16 encoder (12 layers) with a 9-class head, fine-tuned on "
            "FairFace.",
            parameters="86 M",
            download="~330 MB",
            license="Not stated on the model card (FairFace data: CC BY 4.0).",
            limits="Expects one cropped, frontal face; full photos and several faces give "
            "unreliable results.",
            limitations="Apparent age only, learnt from annotator guesses; often off by one "
            "bucket. Lighting, make-up and image quality shift results, and errors differ "
            "between demographic groups. Never use it to make decisions about people.",
            tips=("Look at how the probability spreads over neighbouring age ranges.",),
            links=(
                ("FairFace paper", "https://arxiv.org/abs/1908.04913"),
                ("ViT paper", "https://arxiv.org/abs/2010.11929"),
            ),
        ),
        output_label="Age range",
        keywords=("age estimation", "face", "fairface"),
    ),
    Analyzer(
        "image-zero-shot",
        "Image",
        "Zero-shot classification / CLIP",
        "Classify an image against any labels you type, with no training.",
        zero_shot.analyze,
        (IMAGE,),
        (
            Setting(
                "labels",
                "Labels",
                zero_shot.DEFAULT_LABELS,
                f"Comma-separated candidate labels (2 to {zero_shot.MAX_LABELS}).",
            ),
            Setting(
                "prompt_template",
                "Prompt template",
                zero_shot.DEFAULT_PROMPT_TEMPLATE,
                "Sentence each label is placed into; {} marks where the label goes.",
                advanced=True,
            ),
        ),
        "labels",
        (zero_shot.MODEL_ID,),
        About(
            task="zero-shot-image-classification",
            summary="Ranks your own text labels by how well they describe the image.",
            demonstrates="Contrastive image-text embeddings: an image encoder and a text "
            "encoder map into one shared space, so any sentence can act as a class.",
            how=(
                "Put each label into the prompt template, e.g. 'a photo of a cat.'.",
                "Encode the image (224×224, 32×32 patches) and every prompt into 512-d vectors.",
                "Take the cosine similarity between the image and each prompt.",
                "Multiply by the learned logit scale (≈100) and softmax over your labels.",
            ),
            architecture="CLIP: ViT-B/32 image encoder plus a 12-layer text transformer, "
            "trained contrastively on 400 M image-caption pairs.",
            parameters="151 M",
            download="~600 MB",
            license="MIT (OpenAI CLIP repository; the model card has no license tag).",
            limits="Image resized and centre-cropped to 224×224; up to 20 labels, each prompt "
            "at most 77 tokens.",
            limitations="Scores are relative to the labels you give and always add up to 100%, "
            "so an image of none of them still gets a confident winner. Web-caption training "
            "brings social biases; weak at counting and fine-grained details.",
            tips=(
                "Change the template to 'a drawing of a {}.' and watch the scores move.",
                "Add a plausible distractor label and see how the probability is redistributed.",
            ),
            links=(
                ("CLIP paper", "https://arxiv.org/abs/2103.00020"),
                ("CLIP docs", "https://huggingface.co/docs/transformers/model_doc/clip"),
            ),
        ),
        samples=(CATS, PARROTS),
        output_label="Labels",
        keywords=("clip", "contrastive", "embeddings", "open vocabulary"),
    ),
    Analyzer(
        "image-object-detection",
        "Image",
        "Object detection / YOLOS",
        "Box and label the everyday (COCO) objects in a photo.",
        object_detection.analyze,
        (IMAGE,),
        (
            Setting(
                "threshold",
                "Confidence threshold",
                object_detection.DEFAULT_THRESHOLD,
                "Hide detections scored below this.",
                object_detection.MIN_THRESHOLD,
                object_detection.MAX_THRESHOLD,
                step=0.05,
            ),
            Setting(
                "max_objects",
                "Max objects",
                object_detection.DEFAULT_MAX_OBJECTS,
                "Most confident detections to keep.",
                1,
                object_detection.MAX_MAX_OBJECTS,
                advanced=True,
            ),
        ),
        "annotated",
        (object_detection.MODEL_ID,),
        About(
            task="object-detection",
            summary="Draws a labelled box around each object it finds, from the 80 COCO "
            "categories (person, car, cat, remote...).",
            demonstrates="Detection as set prediction: a plain ViT with 100 extra [DET] tokens, "
            "each of which learns to output one object (or 'no object'), with no anchors or NMS.",
            how=(
                "Resize the image (shortest side 512) and normalise its pixels.",
                "Run the ViT over the patch tokens plus 100 [DET] tokens.",
                "Each [DET] token predicts class logits and a box; softmax the classes.",
                "Drop 'no object' and low scores; scale boxes to the original image.",
            ),
            architecture="YOLOS-Tiny: a DeiT-Tiny ViT encoder with 100 detection tokens and "
            "MLP heads for class and box, trained on COCO 2017 (28.7 box AP).",
            parameters="6.5 M",
            download="~25 MB",
            license="Apache-2.0",
            limits="At most 100 objects per image; small objects are often missed at this "
            "input resolution.",
            limitations="The tiny model is fast but much less accurate than larger detectors; "
            "it may report the same object twice. Only the 80 COCO categories.",
            tips=(
                "Lower the threshold to 0.2 to see the less confident guesses.",
                "Compare with open-vocabulary detection (OWL-ViT) on the same photo.",
            ),
            links=(
                ("YOLOS paper", "https://arxiv.org/abs/2106.00666"),
                ("COCO dataset", "https://cocodataset.org/"),
            ),
        ),
        samples=(CATS, AIRPORT),
        output_label="Detections",
        keywords=("yolos", "bounding box", "coco", "detr"),
    ),
    Analyzer(
        "image-open-vocab-detection",
        "Image",
        "Open-vocabulary detection / OWL-ViT",
        "Find objects you describe in words, even ones outside any fixed class list.",
        open_vocab_detection.analyze,
        (IMAGE,),
        (
            Setting(
                "queries",
                "Objects to find",
                open_vocab_detection.DEFAULT_QUERIES,
                f"Comma-separated descriptions (up to {open_vocab_detection.MAX_QUERIES}).",
            ),
            Setting(
                "threshold",
                "Score threshold",
                open_vocab_detection.DEFAULT_THRESHOLD,
                "Hide matches scored below this; OWL-ViT scores are low, ~0.1 is typical.",
                open_vocab_detection.MIN_THRESHOLD,
                open_vocab_detection.MAX_THRESHOLD,
                step=0.01,
            ),
        ),
        "annotated",
        (open_vocab_detection.MODEL_ID,),
        About(
            task="zero-shot-object-detection",
            summary="Draws boxes around the things you describe in text, such as 'cat, "
            "remote control' or 'red umbrella'.",
            demonstrates="CLIP-style image-text matching applied per image patch: every patch "
            "predicts a box and an embedding that is compared with each text query.",
            how=(
                "Turn each query into a caption, 'a photo of a <query>', and encode it.",
                "Resize the image to 768×768 and encode its 576 patches (32×32 pixels).",
                "Each patch predicts a box and is scored against every query.",
                "Keep each patch's best query, drop scores below the threshold, scale boxes.",
            ),
            architecture="OWL-ViT: CLIP ViT-B/32 image and text encoders with light box and "
            "class heads, fine-tuned for detection on COCO and OpenImages.",
            parameters="153 M",
            download="~600 MB",
            license="Apache-2.0",
            limits="Up to 10 queries of at most 16 tokens each; input resized to 768×768.",
            limitations="Overlapping duplicate boxes are not suppressed; unusual or abstract "
            "queries give weak, noisy matches, and scores are not calibrated probabilities.",
            tips=(
                "Try 'cat ear, cat nose' on the cats sample to find parts of objects.",
                "Raise the threshold to remove weak duplicate boxes.",
            ),
            links=(
                ("OWL-ViT paper", "https://arxiv.org/abs/2205.06230"),
                ("OWL-ViT docs", "https://huggingface.co/docs/transformers/model_doc/owlvit"),
            ),
        ),
        samples=(CATS, PARROTS),
        output_label="Matches",
        keywords=("owl-vit", "zero-shot detection", "text query", "grounding"),
    ),
    Analyzer(
        "image-segmentation",
        "Image",
        "Semantic segmentation / SegFormer",
        "Colour every pixel by what it shows: sky, road, wall, person, car...",
        segmentation.analyze,
        (IMAGE,),
        (
            Setting(
                "min_area",
                "Minimum area (%)",
                segmentation.DEFAULT_MIN_AREA,
                "Hide classes covering less of the image than this.",
                segmentation.MIN_MIN_AREA,
                segmentation.MAX_MIN_AREA,
                step=0.5,
            ),
        ),
        "annotated",
        (segmentation.MODEL_ID,),
        About(
            task="image-segmentation",
            summary="Assigns each pixel one of 150 ADE20K scene classes and shows one mask per "
            "class with its share of the image.",
            demonstrates="Dense prediction with a transformer: instead of one label per image, "
            "the model outputs class scores for every position.",
            how=(
                "Resize the image to 512×512 and normalise its pixels.",
                "A hierarchical transformer encoder builds features at four resolutions.",
                "An all-MLP decoder fuses them into 150 class scores on a 128×128 grid.",
                "Upsample to the original size, take the best class per pixel, split into masks.",
            ),
            architecture="SegFormer-B0: Mix Transformer (MiT-B0) encoder and an all-MLP "
            "decoder, fine-tuned on ADE20K at 512×512.",
            parameters="3.8 M",
            download="~15 MB",
            license="NVIDIA Source Code License for SegFormer (non-commercial use).",
            limits="Input resized to 512×512, so thin or distant objects blur at the edges.",
            limitations="Scene-parsing classes only: there is no 'cat' or 'dog', just "
            "'animal', and the tiny B0 model may call animals 'person'. Same-class objects "
            "merge into one mask (semantic, not instance segmentation).",
            tips=(
                "Set the minimum area to 0 to see every class the model found.",
                "Street and room scenes suit ADE20K best; try the airport sample.",
            ),
            links=(
                ("SegFormer paper", "https://arxiv.org/abs/2105.15203"),
                ("ADE20K dataset", "https://ade20k.csail.mit.edu/"),
            ),
        ),
        samples=(AIRPORT, CATS),
        output_label="Segments",
        keywords=("segformer", "ade20k", "scene parsing", "masks"),
    ),
    Analyzer(
        "image-depth",
        "Image",
        "Depth estimation / Depth Anything V2",
        "Estimate how far away every pixel is from a single photo.",
        depth.analyze,
        (IMAGE,),
        (
            Setting(
                "colormap",
                "Colour map",
                depth.DEFAULT_COLORMAP,
                "How depth is coloured; near is always bright.",
                choices=depth.COLORMAPS,
            ),
        ),
        "image",
        (depth.MODEL_ID,),
        About(
            task="depth-estimation",
            summary="Produces a depth map of the photo: bright regions are near the camera, "
            "dark regions are far away.",
            demonstrates="A ViT backbone (DINOv2) reused for dense regression: patch tokens "
            "from several layers are reassembled into a per-pixel map.",
            how=(
                "Resize the image so both sides are multiples of 14 (about 518 px) and normalise.",
                "Encode the patches with a DINOv2 ViT-Small encoder.",
                "A DPT head fuses four layers into one relative inverse-depth value per pixel.",
                "Resize to the original size, scale to 0–1 and colour it.",
            ),
            architecture="Depth Anything V2 Small: DINOv2 ViT-S encoder with a DPT decoder, "
            "trained on ~595 K synthetic labelled and ~62 M pseudo-labelled real images.",
            parameters="25 M",
            download="~100 MB",
            license="Apache-2.0",
            limits="Any size; processed at about 518 px, so fine detail is smoothed.",
            limitations="Relative depth only: values have no unit and are rescaled per image, "
            "so two maps are not comparable. Glass, mirrors and sky can be wrong.",
            tips=(
                "Switch to the gray colour map to read depth as brightness.",
                "Try a photo with a long corridor or street for a smooth near-to-far gradient.",
            ),
            links=(
                ("Depth Anything V2 paper", "https://arxiv.org/abs/2406.09414"),
                ("DPT paper", "https://arxiv.org/abs/2103.13413"),
            ),
        ),
        samples=(CATS, AIRPORT),
        output_label="Depth map",
        keywords=("monocular depth", "dpt", "dinov2", "3d"),
    ),
    Analyzer(
        "image-super-resolution",
        "Image",
        "Super-resolution / Swin2SR",
        "Upscale a small image 2× and let a transformer fill in the detail.",
        super_resolution.analyze,
        (IMAGE,),
        (
            Setting(
                "max_side",
                "Max input side (px)",
                super_resolution.DEFAULT_MAX_SIDE,
                "Larger inputs are shrunk to this first to keep time and GPU memory low.",
                super_resolution.MIN_MAX_SIDE,
                super_resolution.MAX_MAX_SIDE,
                step=32,
                advanced=True,
            ),
        ),
        "image",
        (super_resolution.MODEL_ID,),
        About(
            task="image-to-image",
            summary="Doubles the width and height of an image, predicting the missing pixels.",
            demonstrates="Transformers for low-level vision: Swin attention within shifted "
            "8×8 windows restores texture, and pixel-shuffle builds the larger image.",
            how=(
                "Shrink the image if its longer side exceeds the maximum input side.",
                "Scale pixels to 0–1 and pad so both sides are multiples of 8.",
                "Run the Swin V2 transformer blocks and a pixel-shuffle upsampler.",
                "Crop the padding, clamp to 0–1 and convert to an 8-bit image.",
            ),
            architecture="Swin2SR (classical SR, ×2): convolutional stem, Swin Transformer V2 "
            "blocks with 8×8 windows and a pixel-shuffle upsampler (classical ×2 setting).",
            parameters="12 M",
            download="~50 MB",
            license="Apache-2.0",
            limits="Inputs larger than the maximum side (default 320 px, up to 512) are shrunk "
            "first, because memory and time grow with the pixel count.",
            limitations="Invents plausible detail rather than recovering the truth; trained on "
            "clean bicubic downscaling, so JPEG artefacts and noise can be amplified.",
            tips=("Zoom into the result and the input side by side to compare edges.",),
            links=(
                ("Swin2SR paper", "https://arxiv.org/abs/2209.11345"),
                ("Swin2SR docs", "https://huggingface.co/docs/transformers/model_doc/swin2sr"),
            ),
        ),
        samples=(PARROTS, CATS),
        output_label="Upscaled image",
        keywords=("upscale", "super resolution", "swin", "enhance"),
    ),
)
