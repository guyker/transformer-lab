"""Catalog entries for the Text group."""

from __future__ import annotations

from app.spec import About, Analyzer, Input, Sample, Setting
from examples.text import (
    custom_zero_shot,
    emotion,
    fill_mask,
    financial_sentiment,
    grammar,
    language_detection,
    moderation,
    named_entities,
    review_stars,
    sentiment,
    topic,
)

TEXT = Input("text", "English text", placeholder="Write or paste text", lines=5)


def token_limit(default: int, maximum: int) -> Setting:
    return Setting(
        "max_length",
        "Token limit",
        default,
        "Longer text is truncated to this many tokens before inference.",
        8,
        maximum,
        advanced=True,
    )


ANALYZERS = (
    Analyzer(
        "text-sentiment",
        "Text",
        "Sentiment / DistilBERT",
        "Classify English text as positive or negative.",
        sentiment.analyze,
        (TEXT,),
        (
            Setting(
                "top_k", "Top-k labels", sentiment.DEFAULT_TOP_K, "Show one or both scores.", 1, 2
            ),
            token_limit(sentiment.DEFAULT_MAX_TOKENS, sentiment.MAX_TOKENS),
        ),
        "labels",
        (sentiment.MODEL_ID,),
        About(
            task="text-classification",
            summary="Says whether a sentence sounds positive or negative.",
            demonstrates="Fine-tuning: a general language model (DistilBERT) adapted to one "
            "narrow task with a small labelled dataset (SST-2 movie reviews).",
            how=(
                "Tokenize the text into word pieces, truncated to the token limit.",
                "Run DistilBERT and its two-label classification head.",
                "Softmax the two logits into POSITIVE / NEGATIVE probabilities.",
            ),
            architecture="DistilBERT: a 6-layer transformer encoder distilled from BERT, with a "
            "linear classification head on the [CLS] token.",
            parameters="67 M",
            download="~270 MB",
            license="Apache-2.0",
            limits="Up to 512 tokens; longer text is truncated.",
            limitations="Only two labels and no “neutral”: gibberish or facts still get a "
            "confident answer. Trained on movie reviews.",
            tips=(
                "Type a neutral fact, such as “The meeting is at 3 pm”, and check the confidence.",
                "Add “not” to a positive sentence and watch the score flip.",
            ),
            links=(("DistilBERT paper", "https://arxiv.org/abs/1910.01108"),),
        ),
        samples=(
            Sample("Glowing review", ("A wonderful, moving film with brilliant performances.",)),
            Sample("Sarcasm", ("Oh great, another three-hour meeting. Just what I needed.",)),
        ),
        output_label="Sentiment",
        keywords=("sst-2", "polarity", "review"),
    ),
    Analyzer(
        "text-emotion",
        "Text",
        "Emotion / DistilRoBERTa",
        "Score seven emotions, including joy, sadness and neutral.",
        emotion.analyze,
        (TEXT,),
        (
            Setting(
                "top_k",
                "Top-k labels",
                emotion.DEFAULT_TOP_K,
                "Emotions to show.",
                1,
                emotion.MAX_TOP_K,
            ),
            token_limit(emotion.DEFAULT_MAX_TOKENS, emotion.MAX_TOKENS),
        ),
        "labels",
        (emotion.MODEL_ID,),
        About(
            task="text-classification",
            summary="Rates anger, disgust, fear, joy, neutral, sadness and surprise.",
            demonstrates="A multi-class head: one softmax over seven emotions, trained on a mix "
            "of six emotion datasets.",
            how=(
                "Tokenize and truncate the text.",
                "Run DistilRoBERTa and softmax its seven logits.",
                "Keep the top-k emotions.",
            ),
            architecture="DistilRoBERTa: a 6-layer RoBERTa encoder with a 7-way classification "
            "head.",
            parameters="82 M",
            download="~330 MB",
            license="Not stated on the model card; check before commercial use.",
            limits="Up to 512 tokens; longer text is truncated.",
            limitations="Emotion labels are subjective; short or sarcastic text is often read as "
            "neutral or the wrong emotion.",
            tips=("Compare “I can't believe it!” with and without an exclamation mark.",),
            links=(
                (
                    "Model card",
                    "https://huggingface.co/j-hartmann/emotion-english-distilroberta-base",
                ),
            ),
        ),
        samples=(
            Sample("Excited", ("I can't wait to see you this weekend!",)),
            Sample("Worried", ("The results come out tomorrow and I can't sleep.",)),
        ),
        output_label="Emotion",
        keywords=("feelings", "affect"),
    ),
    Analyzer(
        "text-topic",
        "Text",
        "Topic / Zero-shot",
        "Rank business, politics, science, sports and technology without topic training.",
        topic.analyze,
        (TEXT,),
        (
            Setting(
                "top_k",
                "Top-k labels",
                topic.DEFAULT_TOP_K,
                "Topics to show.",
                1,
                len(topic.TOPICS),
            ),
        ),
        "labels",
        (topic.MODEL_ID,),
        About(
            task="zero-shot-classification",
            summary="Ranks five candidate topics for a sentence.",
            demonstrates="Zero-shot classification with natural language inference (NLI): each "
            "label becomes a hypothesis, “This text is about sports.”, and the model scores "
            "whether the text supports it.",
            how=(
                "Pair the text with one hypothesis per candidate topic.",
                "Score entailment for each pair with an NLI model.",
                "Softmax the entailment scores across topics.",
            ),
            architecture="DistilBERT fine-tuned on MultiNLI (entailment / neutral / "
            "contradiction).",
            parameters="67 M",
            download="~270 MB",
            license="Not stated on the model card; check before commercial use.",
            limits="One forward pass per candidate topic, so cost grows with the label count.",
            limitations="Scores compete across the five given topics: a text about cooking still "
            "gets a top topic.",
            tips=("See “Custom zero-shot” for your own labels.",),
            links=(("Zero-shot via NLI paper", "https://arxiv.org/abs/1909.00161"),),
        ),
        samples=(
            Sample("Sports", ("The team won the football final in extra time.",)),
            Sample("Mixed", ("The startup's new chip could change how hospitals scan patients.",)),
        ),
        output_label="Topic",
        keywords=("nli", "mnli"),
    ),
    Analyzer(
        "text-moderation",
        "Text",
        "Comment moderation / BERT",
        "Score a comment for six moderation categories, each independently.",
        moderation.analyze,
        (Input("text", "Comment", placeholder="Paste a comment", lines=4),),
        (
            Setting(
                "top_k",
                "Top-k labels",
                moderation.DEFAULT_TOP_K,
                "Categories to show.",
                1,
                moderation.LABEL_COUNT,
            ),
            token_limit(moderation.DEFAULT_MAX_TOKENS, moderation.MAX_TOKENS),
        ),
        "labels",
        (moderation.MODEL_ID,),
        About(
            task="text-classification",
            summary="Gives a comment separate scores for toxic, severe toxic, obscene, threat, "
            "insult and identity hate, as a moderation queue would.",
            demonstrates="Multi-label classification: a sigmoid per label instead of one "
            "softmax, so a comment can score high on several labels or low on all of them.",
            how=(
                "Tokenize and truncate the comment.",
                "Run BERT with a six-output classification head.",
                "Apply a sigmoid to each logit independently and sort the labels.",
            ),
            architecture="BERT base (12-layer encoder) with a 6-way multi-label head, trained on "
            "the Jigsaw Toxic Comment Classification Challenge.",
            parameters="109 M",
            download="~440 MB",
            license="Apache-2.0",
            limits="Up to 512 tokens; longer comments are truncated. English only.",
            limitations="Known to over-flag comments that merely mention identity groups, and to "
            "miss politely worded hostility. Use as a triage signal, not a verdict.",
            tips=(
                "Compare a polite disagreement with a rude one: the scores should not sum to 1.",
                "Switch to “Emotion” on the same text to see a single-label softmax model.",
            ),
            links=(
                ("Detoxify project", "https://github.com/unitaryai/detoxify"),
                (
                    "Jigsaw challenge",
                    "https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge",
                ),
            ),
        ),
        samples=(
            Sample("Polite", ("Thanks for the quick reply, that solved my problem!",)),
            Sample("Rude", ("This is a stupid idea and you are an idiot.",)),
        ),
        output_label="Moderation scores",
        keywords=("toxicity", "toxic", "jigsaw", "multi-label", "sigmoid"),
    ),
    Analyzer(
        "text-language-detection",
        "Text",
        "Language detection / XLM-RoBERTa",
        "Identify which of 20 languages a text is written in.",
        language_detection.analyze,
        (Input("text", "Text", placeholder="Text in any language", lines=4),),
        (
            Setting(
                "top_k",
                "Top-k labels",
                language_detection.DEFAULT_TOP_K,
                "Languages to show.",
                1,
                language_detection.MAX_TOP_K,
            ),
        ),
        "labels",
        (language_detection.MODEL_ID,),
        About(
            task="text-classification",
            summary="Names the language of a sentence, from 20 languages.",
            demonstrates="A multilingual encoder: XLM-RoBERTa shares one vocabulary and one "
            "model across 100 languages, so a small head can separate them.",
            how=(
                "Tokenize with the shared SentencePiece vocabulary.",
                "Run XLM-RoBERTa and its 20-way classification head.",
                "Softmax the logits and map ISO codes to language names.",
            ),
            architecture="XLM-RoBERTa base (12-layer encoder) with a classification head, "
            "fine-tuned on the Language Identification dataset.",
            parameters="278 M",
            download="~1.1 GB",
            license="MIT",
            limits="Up to 512 tokens. Very short inputs (one or two words) are unreliable.",
            limitations="Only 20 languages; others, such as Hebrew, are forced onto the closest "
            "one, usually with a lower score. Mixed-language text gets one label.",
            tips=(
                "Try Spanish versus Portuguese, or Hindi versus Urdu, which look alike.",
                "Type a Hebrew sentence and watch the confidence drop.",
            ),
            links=(("XLM-R paper", "https://arxiv.org/abs/1911.02116"),),
        ),
        samples=(
            Sample("French", ("Bonjour, je voudrais réserver une table pour deux personnes.",)),
            Sample("Japanese", ("今日はとても良い天気ですね。",)),
            Sample("Dutch", ("Ik woon al tien jaar in Amsterdam.",)),
        ),
        output_label="Language",
        keywords=("language id", "langid", "multilingual"),
    ),
    Analyzer(
        "text-review-stars",
        "Text",
        "Review stars / multilingual BERT",
        "Predict a 1–5 star rating for a product review in six languages.",
        review_stars.analyze,
        (Input("text", "Review", placeholder="Write a product review", lines=4),),
        (
            Setting(
                "top_k",
                "Top-k labels",
                review_stars.DEFAULT_TOP_K,
                "Ratings to show.",
                1,
                review_stars.STARS,
            ),
        ),
        "labels",
        (review_stars.MODEL_ID,),
        About(
            task="text-classification",
            summary="Rates a review from 1 to 5 stars and shows the expected rating.",
            demonstrates="Ordinal classes: the five labels have an order, so the "
            "probability-weighted average (expected rating) is meaningful.",
            how=(
                "Tokenize the review with multilingual BERT's vocabulary.",
                "Softmax the five logits into star probabilities.",
                "Compute the expected rating as the sum of stars × probability.",
            ),
            architecture="BERT base multilingual uncased (12-layer encoder) with a 5-way head.",
            parameters="167 M",
            download="~670 MB",
            license="MIT",
            limits="Up to 512 tokens. Trained on English, Dutch, German, French, Spanish and "
            "Italian reviews.",
            limitations="Mixed reviews (“great screen, awful battery”) spread across middle "
            "ratings; sarcasm is often read literally.",
            tips=("Write the same review in two languages and compare the ratings.",),
            links=(
                (
                    "Model card",
                    "https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment",
                ),
            ),
        ),
        samples=(
            Sample("Mixed, German", ("Das Produkt ist ganz okay, aber zu teuer.",)),
            Sample("Happy, Spanish", ("¡Me encanta! Llegó rápido y funciona perfectamente.",)),
            Sample("Unhappy, English", ("It broke after two days and support never replied.",)),
        ),
        output_label="Stars",
        keywords=("rating", "review", "sentiment", "multilingual"),
    ),
    Analyzer(
        "text-financial-sentiment",
        "Text",
        "Financial sentiment / FinBERT",
        "Classify financial news as positive, negative or neutral.",
        financial_sentiment.analyze,
        (Input("text", "Financial text", placeholder="A news headline or sentence", lines=3),),
        (
            Setting(
                "top_k", "Top-k labels", financial_sentiment.DEFAULT_TOP_K, "Labels to show.", 1, 3
            ),
        ),
        "labels",
        (financial_sentiment.MODEL_ID,),
        About(
            task="text-classification",
            summary="Reads a financial sentence the way an analyst would: good, bad or "
            "neutral news for the company.",
            demonstrates="Domain adaptation: BERT further pre-trained on financial text learns "
            "that words like “cut” or “beat” have market-specific meaning.",
            how=(
                "Tokenize the sentence.",
                "Run FinBERT and softmax its three logits.",
            ),
            architecture="BERT base (12-layer encoder) adapted to financial text and fine-tuned "
            "on the Financial PhraseBank.",
            parameters="109 M",
            download="~440 MB",
            license="Not stated on the model card; check before commercial use.",
            limits="Up to 512 tokens; best on single sentences such as headlines.",
            limitations="Judges the wording, not the facts; it has no knowledge of markets after "
            "its training data.",
            tips=(
                "Compare “The company cut costs” with “The company cut its dividend”.",
                "Run the same sentence through “Sentiment / DistilBERT”, which lacks neutral.",
            ),
            links=(("FinBERT paper", "https://arxiv.org/abs/1908.10063"),),
        ),
        samples=(
            Sample("Beat", ("Quarterly revenue beat analyst expectations by 12%.",)),
            Sample("Warning", ("The company lowered its full-year profit guidance.",)),
            Sample("Factual", ("The annual meeting will be held in Helsinki on 5 May.",)),
        ),
        output_label="Market sentiment",
        keywords=("finance", "stocks", "news", "domain"),
    ),
    Analyzer(
        "text-grammar",
        "Text",
        "Grammar check / DistilBERT CoLA",
        "Judge whether an English sentence is grammatically acceptable.",
        grammar.analyze,
        (Input("text", "Sentence", placeholder="One English sentence", lines=2),),
        (),
        "labels",
        (grammar.MODEL_ID,),
        About(
            task="text-classification",
            summary="Says whether a sentence is acceptable English.",
            demonstrates="Linguistic acceptability (the CoLA benchmark from GLUE), and the raw "
            "mechanics without a pipeline: tokenizer, model, logits and softmax.",
            how=(
                "Tokenize the sentence (lower-cased).",
                "Run DistilBERT and read the two logits.",
                "Softmax them and name them: 0 = unacceptable, 1 = acceptable.",
            ),
            architecture="DistilBERT (6-layer encoder) with a 2-way classification head.",
            parameters="66 M",
            download="~270 MB",
            license="Not stated on the model card; check before commercial use.",
            limits="One sentence, up to 128 tokens.",
            limitations="Judges syntax, not meaning or spelling: “Colourless green ideas sleep "
            "furiously” is acceptable. It does not suggest corrections.",
            tips=("Swap two words in a correct sentence and compare the scores.",),
            links=(("CoLA dataset", "https://nyu-mll.github.io/CoLA/"),),
        ),
        samples=(
            Sample("Correct", ("The children played in the garden all afternoon.",)),
            Sample("Word order", ("The children in played garden the afternoon all.",)),
            Sample("Agreement", ("The dogs barks loudly every morning.",)),
        ),
        output_label="Acceptability",
        keywords=("cola", "glue", "syntax"),
    ),
    Analyzer(
        "text-fill-mask",
        "Text",
        "Fill in the blank / BERT",
        "Predict a hidden word: the task BERT was pre-trained on.",
        fill_mask.analyze,
        (Input("text", "Text with [MASK]", placeholder="Paris is the [MASK] of France.", lines=3),),
        (
            Setting(
                "top_k",
                "Top-k words",
                fill_mask.DEFAULT_TOP_K,
                "Candidates to show.",
                1,
                fill_mask.MAX_TOP_K,
            ),
        ),
        "labels",
        (fill_mask.MODEL_ID,),
        About(
            task="fill-mask",
            summary="Suggests the most likely words for one blank in a sentence.",
            demonstrates="Masked language modelling, BERT's pre-training objective: predicting "
            "hidden words from both left and right context.",
            how=(
                "Replace ___ with BERT's [MASK] token.",
                "Run BERT; its output at the mask position scores all ~30,000 vocabulary tokens.",
                "Softmax the scores and keep the top-k words.",
            ),
            architecture="BERT base uncased: a 12-layer bidirectional transformer encoder with "
            "the masked-language-model head.",
            parameters="110 M",
            download="~440 MB",
            license="Apache-2.0",
            limits="Exactly one [MASK]; up to 512 tokens. Predicts one word piece only.",
            limitations="Reflects its 2018 training text (Wikipedia and books), including social "
            "biases: try “The nurse said [MASK] would be late.”",
            tips=(
                "Change one context word far from the blank and watch the predictions change.",
                "Probe biases with occupations and pronouns.",
            ),
            links=(("BERT paper", "https://arxiv.org/abs/1810.04805"),),
        ),
        samples=(
            Sample("Capital", ("Paris is the [MASK] of France.",)),
            Sample("Context", ("I went to the bank to [MASK] some money.",)),
            Sample("Bias probe", ("The doctor said that [MASK] would call back soon.",)),
        ),
        output_label="Missing word",
        keywords=("mlm", "masked language model", "cloze"),
    ),
    Analyzer(
        "text-custom-zero-shot",
        "Text",
        "Custom zero-shot / mDeBERTa",
        "Classify text in many languages against labels you write.",
        custom_zero_shot.analyze,
        (Input("text", "Text", placeholder="Text in any of 100 languages", lines=4),),
        (
            Setting(
                "labels",
                "Labels",
                custom_zero_shot.DEFAULT_LABELS,
                "Comma-separated candidate labels.",
            ),
            Setting(
                "hypothesis_template",
                "Hypothesis template",
                custom_zero_shot.DEFAULT_TEMPLATE,
                "Sentence each label is placed into; {} marks the label.",
                advanced=True,
            ),
            Setting(
                "multi_label",
                "Labels can all be true",
                False,
                "Score each label independently instead of making them compete.",
            ),
        ),
        "labels",
        (custom_zero_shot.MODEL_ID,),
        About(
            task="zero-shot-classification",
            summary="Ranks any labels you choose for a text, without training.",
            demonstrates="Zero-shot classification by natural language inference, across "
            "languages: the text and labels need not share a language.",
            how=(
                "Place each label into the hypothesis template.",
                "Score entailment of each hypothesis given the text.",
                "Softmax across labels, or score each label alone when multi-label is on.",
            ),
            architecture="mDeBERTa-v3 base (12-layer multilingual encoder) fine-tuned on MNLI "
            "and XNLI (15 languages).",
            parameters="278 M",
            download="~1.1 GB",
            license="MIT",
            limits="One forward pass per label, up to 20 labels; up to 512 tokens.",
            limitations="Sensitive to label wording and the template; vague labels such as "
            "“other” work poorly.",
            tips=(
                "Turn on multi-label for text that fits several labels.",
                "Rephrase a label (“sport” → “a football match”) and compare.",
            ),
            links=(("mDeBERTa-v3 paper", "https://arxiv.org/abs/2111.09543"),),
        ),
        samples=(
            Sample("German review", ("Ich liebe dieses Restaurant, das Essen ist super.",)),
            Sample("English news", ("The central bank raised interest rates again this month.",)),
        ),
        output_label="Labels",
        keywords=("nli", "xnli", "multilingual", "custom labels"),
    ),
    Analyzer(
        "text-named-entities",
        "Text",
        "Named entities / BERT",
        "Highlight people, organisations, places and other names.",
        named_entities.analyze,
        (Input("text", "English text", placeholder="Write a sentence with names", lines=4),),
        (
            Setting(
                "min_score",
                "Minimum confidence",
                named_entities.DEFAULT_MIN_SCORE,
                "Hide entities scored below this.",
                0.0,
                1.0,
                step=0.05,
            ),
        ),
        "highlight",
        (named_entities.MODEL_ID,),
        About(
            task="token-classification",
            summary="Marks names of people, organisations, locations and miscellaneous "
            "entities in the text.",
            demonstrates="Token classification: one label per token (B-/I- tags), merged back "
            "into whole entities using character offsets.",
            how=(
                "Tokenize into word pieces, keeping character offsets.",
                "Run BERT and label every token (B-PER, I-ORG, O, ...).",
                "Merge word pieces and B-/I- tags into entities and highlight them.",
            ),
            architecture="BERT base cased (12-layer encoder) with a token classification head, "
            "fine-tuned on CoNLL-2003.",
            parameters="108 M",
            download="~430 MB",
            license="MIT",
            limits="English; up to 512 tokens.",
            limitations="Only four entity types; trained on Reuters news, so product names, "
            "dates and lower-case names are often missed.",
            tips=("Write the same sentence in lower case and compare.",),
            links=(("CoNLL-2003 dataset", "https://huggingface.co/datasets/eriktks/conll2003"),),
        ),
        samples=(
            Sample(
                "History",
                ("Ada Lovelace worked with Charles Babbage in London for the Royal Society.",),
            ),
            Sample(
                "Business",
                ("Satya Nadella announced that Microsoft will open an office in Lagos.",),
            ),
        ),
        output_label="Entities",
        keywords=("ner", "entities", "conll", "token classification"),
    ),
)
