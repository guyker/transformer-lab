# Examples

Each file here is a self-contained, top-to-bottom readable example, grouped in one package per
catalog group. They import only small helpers from `core/` (audio and image loading, device
choice, result types, CLI) and **never** the UI. Every module declares its checkpoint as
`MODEL_ID`, explains the model-specific steps in comments, and runs from the command line:

```powershell
uv run python -m examples.<group>.<name> --help
uv run python -m examples.text.sentiment "I enjoyed this film." --max-length 64
uv run python -m examples.image.object_detection photo.jpg --threshold 0.5
uv run python -m examples.audio.genre_pipeline path\to\song.mp3 --overlap-seconds 5
uv run python -m examples.image.depth photo.jpg --output depth.png   # image/audio results are saved
```

For the music genre examples, read the pipeline version first, then the step-by-step one. Both use
`GENRE_MODEL_ID` from [`audio/__init__.py`](audio/__init__.py) and must give the same answer;
the notebooks [`01_genre_pipeline.ipynb`](../notebooks/01_genre_pipeline.ipynb) and
[`02_genre_step_by_step.ipynb`](../notebooks/02_genre_step_by_step.ipynb) mirror them.

### Audio

| Example | Module | Model | What it shows |
|---|---|---|---|
| Music genre / Pipeline | [`audio/genre_pipeline.py`](audio/genre_pipeline.py) | `sanchit-gandhi/distilhubert-finetuned-gtzan` | Predict ten GTZAN genres with the Hugging Face audio-classification pipeline. |
| Music genre / Step by step | [`audio/genre_step_by_step.py`](audio/genre_step_by_step.py) | `sanchit-gandhi/distilhubert-finetuned-gtzan` | The same model with an explicit feature extractor, forward pass and softmax. |
| Speech commands / Wav2Vec2 | [`audio/speech_commands.py`](audio/speech_commands.py) | `superb/wav2vec2-base-superb-ks` | Recognise one short spoken command such as yes, stop or go. |
| Speech transcription / Whisper | [`audio/speech_transcription.py`](audio/speech_transcription.py) | `openai/whisper-tiny.en` | Transcribe an English speech clip up to 30 seconds. |
| Sound events / AST | [`audio/sound_events.py`](audio/sound_events.py) | `MIT/ast-finetuned-audioset-10-10-0.4593` | Tag the sounds in a recording with the 527 AudioSet classes, several at once. |
| Speech emotion / Wav2Vec2 | [`audio/speech_emotion.py`](audio/speech_emotion.py) | `superb/wav2vec2-base-superb-er` | Recognise whether a speaker sounds neutral, happy, angry or sad. |
| Multilingual transcription / Whisper | [`audio/multilingual_transcription.py`](audio/multilingual_transcription.py) | `openai/whisper-tiny` | Transcribe speech in about 100 languages, detecting the language or forcing one. |
| Speech translation / Whisper | [`audio/speech_translation.py`](audio/speech_translation.py) | `openai/whisper-tiny` | Translate speech in another language straight into English text. |
| Timestamped transcript / Whisper | [`audio/timestamped_transcript.py`](audio/timestamped_transcript.py) | `openai/whisper-tiny.en` | Transcribe English speech into lines with start and end times. |
| Spoken language / Whisper | [`audio/language_id.py`](audio/language_id.py) | `openai/whisper-tiny` | Identify the spoken language from Whisper's language-token probabilities. |
| Zero-shot sounds / CLAP | [`audio/zero_shot.py`](audio/zero_shot.py) | `laion/clap-htsat-unfused` | Match a recording against any sound labels you type, with no training. |
| Text to speech / MMS VITS | [`audio/text_to_speech.py`](audio/text_to_speech.py) | `facebook/mms-tts-eng` | Speak English text aloud with an end-to-end VITS voice. |

### Text

| Example | Module | Model | What it shows |
|---|---|---|---|
| Sentiment / DistilBERT | [`text/sentiment.py`](text/sentiment.py) | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | Classify English text as positive or negative. |
| Emotion / DistilRoBERTa | [`text/emotion.py`](text/emotion.py) | `j-hartmann/emotion-english-distilroberta-base` | Score seven emotions, including joy, sadness and neutral. |
| Topic / Zero-shot | [`text/topic.py`](text/topic.py) | `typeform/distilbert-base-uncased-mnli` | Rank business, politics, science, sports and technology without topic training. |
| Comment moderation / BERT | [`text/moderation.py`](text/moderation.py) | `unitary/toxic-bert` | Score a comment for six moderation categories, each independently. |
| Language detection / XLM-RoBERTa | [`text/language_detection.py`](text/language_detection.py) | `papluca/xlm-roberta-base-language-detection` | Identify which of 20 languages a text is written in. |
| Review stars / multilingual BERT | [`text/review_stars.py`](text/review_stars.py) | `nlptown/bert-base-multilingual-uncased-sentiment` | Predict a 1–5 star rating for a product review in six languages. |
| Financial sentiment / FinBERT | [`text/financial_sentiment.py`](text/financial_sentiment.py) | `ProsusAI/finbert` | Classify financial news as positive, negative or neutral. |
| Grammar check / DistilBERT CoLA | [`text/grammar.py`](text/grammar.py) | `textattack/distilbert-base-uncased-CoLA` | Judge whether an English sentence is grammatically acceptable. |
| Fill in the blank / BERT | [`text/fill_mask.py`](text/fill_mask.py) | `google-bert/bert-base-uncased` | Predict a hidden word: the task BERT was pre-trained on. |
| Custom zero-shot / mDeBERTa | [`text/custom_zero_shot.py`](text/custom_zero_shot.py) | `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` | Classify text in many languages against labels you write. |
| Named entities / BERT | [`text/named_entities.py`](text/named_entities.py) | `dslim/bert-base-NER` | Highlight people, organisations, places and other names. |

### Image

| Example | Module | Model | What it shows |
|---|---|---|---|
| Image classification / ViT | [`image/vit.py`](image/vit.py) | `google/vit-base-patch16-224` | Predict ImageNet categories with a Vision Transformer. |
| Image classification / ResNet-50 | [`image/resnet.py`](image/resnet.py) | `microsoft/resnet-50` | A convolutional baseline for ViT, written out step by step. |
| Facial expression / ViT | [`image/face_expression.py`](image/face_expression.py) | `trpakov/vit-face-expression` | Recognise seven expressions (happy, sad, angry...) on a cropped face. |
| Age range / ViT | [`image/age.py`](image/age.py) | `nateraw/vit-age-classifier` | Guess a person's age range from a cropped face. |
| Zero-shot classification / CLIP | [`image/zero_shot.py`](image/zero_shot.py) | `openai/clip-vit-base-patch32` | Classify an image against any labels you type, with no training. |
| Object detection / YOLOS | [`image/object_detection.py`](image/object_detection.py) | `hustvl/yolos-tiny` | Box and label the everyday (COCO) objects in a photo. |
| Open-vocabulary detection / OWL-ViT | [`image/open_vocab_detection.py`](image/open_vocab_detection.py) | `google/owlvit-base-patch32` | Find objects you describe in words, even ones outside any fixed class list. |
| Semantic segmentation / SegFormer | [`image/segmentation.py`](image/segmentation.py) | `nvidia/segformer-b0-finetuned-ade-512-512` | Colour every pixel by what it shows: sky, road, wall, person, car... |
| Depth estimation / Depth Anything V2 | [`image/depth.py`](image/depth.py) | `depth-anything/Depth-Anything-V2-Small-hf` | Estimate how far away every pixel is from a single photo. |
| Super-resolution / Swin2SR | [`image/super_resolution.py`](image/super_resolution.py) | `caidas/swin2SR-classical-sr-x2-64` | Upscale a small image 2× and let a transformer fill in the detail. |

### Language

| Example | Module | Model | What it shows |
|---|---|---|---|
| Summarization / DistilBART | [`language/summarization.py`](language/summarization.py) | `sshleifer/distilbart-cnn-12-6` | Condense an English article into a few sentences. |
| Translation / Opus-MT | [`language/translation.py`](language/translation.py) | `Helsinki-NLP/opus-mt-en-de`, `Helsinki-NLP/opus-mt-en-he`, `Helsinki-NLP/opus-mt-en-fr`, `Helsinki-NLP/opus-mt-en-es` | Translate English into German, Hebrew, French or Spanish. |
| Instructions / FLAN-T5 | [`language/instructions.py`](language/instructions.py) | `google/flan-t5-small` | Give a small text-to-text model an instruction and read its answer. |
| Question answering / DistilBERT | [`language/question_answering.py`](language/question_answering.py) | `distilbert/distilbert-base-cased-distilled-squad` | Find the answer to a question inside a passage. |
| Table QA / TAPAS | [`language/table_qa.py`](language/table_qa.py) | `google/tapas-base-finetuned-wtq` | Ask a question about a small table; the model picks cells and an operation. |

### Generation

| Example | Module | Model | What it shows |
|---|---|---|---|
| Story / GPT-2 | [`generation/story.py`](generation/story.py) | `openai-community/gpt2` | Continue a prompt with GPT-2 and tune the sampling knobs. |
| Chat / SmolLM2 | [`generation/chat.py`](generation/chat.py) | `HuggingFaceTB/SmolLM2-360M-Instruct` | Ask a small instruction-tuned model a question, with your own system prompt. |
| Model size / SmolLM2 135M vs 360M | [`generation/model_size.py`](generation/model_size.py) | `HuggingFaceTB/SmolLM2-135M-Instruct`, `HuggingFaceTB/SmolLM2-360M-Instruct` | Run the same prompt through two sizes of one model and compare speed and answers. |

### Vision + language

| Example | Module | Model | What it shows |
|---|---|---|---|
| Image captioning / GIT | [`vision_language/captioning.py`](vision_language/captioning.py) | `microsoft/git-base-coco` | Describe a photo in one sentence. |
| Text recognition (OCR) / TrOCR | [`vision_language/ocr.py`](vision_language/ocr.py) | `microsoft/trocr-small-printed`, `microsoft/trocr-small-handwritten` | Read one line of printed or handwritten text from an image. |
| Visual question answering / ViLT | [`vision_language/visual_qa.py`](vision_language/visual_qa.py) | `dandelin/vilt-b32-finetuned-vqa` | Ask a short question about an image and get the most likely answers. |
| Image search / CLIP | [`vision_language/image_search.py`](vision_language/image_search.py) | `openai/clip-vit-base-patch32` | Rank your images by how well they match a text description. |

### Video

| Example | Module | Model | What it shows |
|---|---|---|---|
| Action recognition / VideoMAE | [`video/action.py`](video/action.py) | `MCG-NJU/videomae-base-finetuned-kinetics` | Name the action in a short clip from 400 Kinetics classes. |
| Zero-shot video classification / X-CLIP | [`video/zero_shot.py`](video/zero_shot.py) | `microsoft/xclip-base-patch32` | Score a clip against your own comma-separated action labels. |

### Code

| Example | Module | Model | What it shows |
|---|---|---|---|
| Language ID / CodeBERTa | [`code/language_id.py`](code/language_id.py) | `huggingface/CodeBERTa-language-id` | Identify the programming language of a snippet. |
| Code completion / CodeGen | [`code/completion.py`](code/completion.py) | `Salesforce/codegen-350M-mono` | Complete a Python function from its signature or docstring. |

### Under the hood

| Example | Module | Model | What it shows |
|---|---|---|---|
| Next-token probabilities / GPT-2 | [`internals/next_token.py`](internals/next_token.py) | `openai-community/gpt2` | See the probability GPT-2 gives each candidate next token. |
| Tokenizer explorer / BPE, WordPiece, SentencePiece | [`internals/tokenizer.py`](internals/tokenizer.py) | `openai-community/gpt2`, `google-bert/bert-base-uncased`, `Qwen/Qwen2.5-0.5B`, `google-t5/t5-small` | See how four tokenizers cut the same text into tokens and ids. |
| Sampling playground / GPT-2 | [`internals/sampling.py`](internals/sampling.py) | `openai-community/gpt2` | See how temperature, top-k and top-p reshape the next-token distribution. |
| Sentence similarity / MiniLM | [`internals/similarity.py`](internals/similarity.py) | `sentence-transformers/all-MiniLM-L6-v2` | Rank sentences by meaning, not shared words, with sentence embeddings. |
| Attention map / BERT | [`internals/attention.py`](internals/attention.py) | `google-bert/bert-base-uncased` | Draw which tokens each token attends to, for any layer and head. |
| Embedding map / MiniLM + PCA | [`internals/embedding_map.py`](internals/embedding_map.py) | `sentence-transformers/all-MiniLM-L6-v2` | Plot words or sentences in 2-D so that similar meanings cluster. |

### Science (command line only)

`science/protein_fill_mask.py` (ESM-2, `facebook/esm2_t6_8M_UR50D`) and
`science/molecule_fill_mask.py` (ChemBERTa, `seyonec/ChemBERTa-zinc-base-v1`) predict a hidden
amino acid or SMILES fragment marked with `_`. They are not in the UI catalog yet.

## The contract

`analyze(<inputs...>, <settings...>)` returns one of the result types in `core/result.py`; the
CLI and the workbench render them without knowing the model. The full contract, including the
catalog entry each example needs, is in [`docs/DESIGN.md`](../docs/DESIGN.md#the-analyzer-contract).
