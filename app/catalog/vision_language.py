"""Catalog entries for the Vision + language group."""

from __future__ import annotations

from app.spec import About, Analyzer, Input, Sample, Setting
from examples.vision_language import captioning, image_search, ocr, visual_qa

GROUP = "Vision + language"
IMAGE = Input("image", "Image")
CATS_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"
PARROTS_URL = (
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/parrots.png"
)
CHONK_URL = (
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/"
    "pipeline-cat-chonk.jpeg"
)
IAM_LINE_URL = (
    "https://huggingface.co/datasets/hf-internal-testing/fixtures_ocr/resolve/main/iam_picture.jpeg"
)
SEARCH_IMAGES = f"{CATS_URL} {PARROTS_URL} {CHONK_URL}"


def max_new_tokens(default: int, maximum: int, minimum: int) -> Setting:
    return Setting(
        "max_new_tokens",
        "Max new tokens",
        default,
        "Stop generating after this many word pieces.",
        minimum,
        maximum,
        advanced=True,
    )


ANALYZERS = (
    Analyzer(
        "vl-captioning",
        GROUP,
        "Image captioning / GIT",
        "Describe a photo in one sentence.",
        captioning.analyze,
        (IMAGE,),
        (
            Setting(
                "num_beams",
                "Beams",
                captioning.DEFAULT_NUM_BEAMS,
                "Candidate captions explored by beam search; 1 is greedy decoding.",
                1,
                captioning.MAX_NUM_BEAMS,
            ),
            max_new_tokens(captioning.DEFAULT_MAX_NEW_TOKENS, captioning.MAX_NEW_TOKENS, 5),
        ),
        "text",
        (captioning.MODEL_ID,),
        About(
            task="image-to-text",
            summary="Writes a short, COCO-style caption for a photo.",
            demonstrates="Generative image-to-text: image patches become a prefix that a "
            "language-model decoder continues, one token at a time, exactly like a text prompt.",
            how=(
                "Resize the image to 224×224 and normalise it (CLIP image processor).",
                "Encode it into patch features with a CLIP ViT image encoder.",
                "Feed the patch features to the text decoder as a prefix.",
                "Generate the caption with beam search and decode the word pieces.",
            ),
            architecture="GIT (GenerativeImage2Text) base: a CLIP ViT-B/16 image encoder and a "
            "6-layer transformer text decoder, fine-tuned on COCO captions.",
            parameters="177 M",
            download="~710 MB",
            license="MIT",
            limits="Any image size; resized to 224×224, so small details are lost. Captions "
            "stop at the max new tokens setting.",
            limitations="Short, generic COCO-style captions; can name objects that are not "
            "there (hallucination) and may reflect biases in COCO's captions.",
            tips=(
                "Compare Beams = 1 (greedy) with Beams = 5 on the same photo.",
                "Lower Max new tokens to 6 and see the caption cut off mid-sentence.",
            ),
            links=(
                ("GIT paper", "https://arxiv.org/abs/2205.14100"),
                ("GIT docs", "https://huggingface.co/docs/transformers/model_doc/git"),
            ),
        ),
        samples=(
            Sample("Two cats", (CATS_URL,)),
            Sample("Parrots", (PARROTS_URL,)),
            Sample("Big cat", (CHONK_URL,)),
        ),
        output_label="Caption",
        keywords=("caption", "describe image", "image to text", "coco"),
    ),
    Analyzer(
        "vl-ocr",
        GROUP,
        "Text recognition (OCR) / TrOCR",
        "Read one line of printed or handwritten text from an image.",
        ocr.analyze,
        (Input("image", "Image of a single line of text"),),
        (
            Setting(
                "style",
                "Text style",
                ocr.DEFAULT_STYLE,
                "Pick the checkpoint fine-tuned on handwriting (IAM) or printed receipts (SROIE).",
                choices=tuple(ocr.MODELS),
            ),
            max_new_tokens(ocr.DEFAULT_MAX_NEW_TOKENS, ocr.MAX_NEW_TOKENS, 4),
        ),
        "text",
        (ocr.PRINTED_MODEL_ID, ocr.MODEL_ID),
        About(
            task="image-to-text",
            summary="Transcribes a cropped image of ONE line of printed or handwritten text.",
            demonstrates="An encoder-decoder transformer for OCR: a vision encoder reads image "
            "patches and a text decoder writes the characters, with no separate "
            "character-detection step.",
            how=(
                "Resize the line image to 384×384 and normalise it.",
                "Encode 16×16 patches with a DeiT vision transformer.",
                "Generate word pieces with a text decoder that cross-attends to the patches.",
                "Decode the word pieces into text.",
            ),
            architecture="TrOCR-small: a DeiT-small image encoder and a 6-layer transformer "
            "text decoder (VisionEncoderDecoderModel).",
            parameters="62 M per checkpoint",
            download="~250 MB per checkpoint",
            license="Not stated on the model cards (Microsoft's TrOCR code is MIT); check "
            "before commercial use.",
            limits="Exactly one line of text: a page, paragraph or photo of a sign with several "
            "lines is squashed to 384×384 and read badly. Crop the line first.",
            limitations="English only. The handwritten model learned from the IAM dataset and "
            "the printed one from receipts, so unusual fonts, scripts or layouts fail; the "
            "decoder's language model may “correct” unusual words (the sample's “industrie” "
            "is read as “industry”).",
            tips=(
                "Run the handwriting sample with the printed checkpoint and compare.",
                "Crop a single line from a screenshot and read it with the printed style.",
            ),
            links=(
                ("TrOCR paper", "https://arxiv.org/abs/2109.10282"),
                ("TrOCR docs", "https://huggingface.co/docs/transformers/model_doc/trocr"),
            ),
        ),
        samples=(Sample("Handwritten word (IAM)", (IAM_LINE_URL,)),),
        output_label="Text",
        keywords=("ocr", "handwriting", "text recognition", "read text"),
    ),
    Analyzer(
        "vl-visual-qa",
        GROUP,
        "Visual question answering / ViLT",
        "Ask a short question about an image and get the most likely answers.",
        visual_qa.analyze,
        (IMAGE, Input("text", "Question", placeholder="How many cats are there?", lines=1)),
        (
            Setting(
                "top_k",
                "Top-k answers",
                visual_qa.DEFAULT_TOP_K,
                "Answers to show.",
                1,
                visual_qa.MAX_TOP_K,
            ),
        ),
        "labels",
        (visual_qa.MODEL_ID,),
        About(
            task="visual-question-answering",
            summary="Answers a question about a photo with a short answer such as “2”, “yes” "
            "or “red”.",
            demonstrates="A single transformer over two modalities: question word pieces and "
            "image patches share one sequence, so every layer can relate words to regions.",
            how=(
                "Tokenize the question (at most 40 tokens) and cut the image into 32×32 patches.",
                "Run both through one transformer encoder.",
                "Score 3,129 frequent VQAv2 answers from the pooled output.",
                "Apply a sigmoid to each answer score and keep the top-k.",
            ),
            architecture="ViLT-B/32: a 12-layer ViT-style transformer over text tokens and image "
            "patches, with a classification head over 3,129 answers.",
            parameters="118 M",
            download="~470 MB",
            license="Apache-2.0",
            limits="Questions over 40 tokens are truncated; the image is resized to about "
            "384 pixels on the short side.",
            limitations="Answers come from a fixed list, so it cannot read text or give long "
            "answers. Scores are independent sigmoids and need not add up to 100%. VQAv2 "
            "biases (e.g. answering “yes” or “2”) show through.",
            tips=(
                "Ask “What color is the bird on the left?” on the parrots sample.",
                "Ask a yes/no question whose answer is obviously no.",
            ),
            links=(
                ("ViLT paper", "https://arxiv.org/abs/2102.03334"),
                ("VQAv2 dataset", "https://visualqa.org/"),
            ),
        ),
        samples=(
            Sample("Count the cats", (CATS_URL, "How many cats are there?")),
            Sample("Parrot colours", (PARROTS_URL, "What color is the bird on the left?")),
            Sample("Yes or no", (CATS_URL, "Is there a dog in the picture?")),
        ),
        output_label="Answer",
        keywords=("vqa", "question", "multimodal"),
    ),
    Analyzer(
        "vl-image-search",
        GROUP,
        "Image search / CLIP",
        "Rank your images by how well they match a text description.",
        image_search.analyze,
        (
            Input("images", "Images to search"),
            Input("text", "Search query", placeholder="a sleeping cat", lines=1),
        ),
        (),
        "gallery",
        (image_search.MODEL_ID,),
        About(
            task="zero-shot-image-classification",
            summary="Sorts a set of images from the best to the worst match for a text query.",
            demonstrates="A shared embedding space: separate image and text encoders, trained "
            "contrastively, put a photo and a sentence describing it close together.",
            how=(
                "Tokenize the query (at most 77 tokens) and resize each image to 224×224.",
                "Embed the query with the text encoder and each image with the image encoder.",
                "Normalise the vectors and compute cosine similarities.",
                "Sort the images by similarity.",
            ),
            architecture="CLIP ViT-B/32: a 12-layer vision transformer and a 12-layer text "
            "transformer, both projecting to 512-dimensional vectors.",
            parameters="151 M",
            download="~600 MB",
            license="Not stated on the model card (OpenAI's CLIP code is MIT); the card "
            "describes the model as intended for research use.",
            limits=f"Up to {image_search.MAX_IMAGES} images per search; images are "
            "centre-cropped to 224×224 and queries are cut at 77 tokens.",
            limitations="Similarities are relative (typically 0.15–0.35), not probabilities. "
            "CLIP is weak at counting, spatial relations and reading text, and it reflects "
            "social biases of its web training data.",
            tips=(
                "Search the sample images for “colorful birds”, then for “an orange cat”.",
                "Try a negation such as “a room without cats” and see that CLIP ignores it.",
            ),
            links=(
                ("CLIP paper", "https://arxiv.org/abs/2103.00020"),
                ("CLIP docs", "https://huggingface.co/docs/transformers/model_doc/clip"),
            ),
        ),
        samples=(
            Sample("Colorful birds", (SEARCH_IMAGES, "colorful birds")),
            Sample("Cats on a couch", (SEARCH_IMAGES, "two cats lying on a couch")),
        ),
        output_label="Ranked images",
        keywords=("clip", "retrieval", "semantic search", "embedding"),
    ),
)
