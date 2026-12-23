"""Catalog entries for the Language group."""

from __future__ import annotations

from app.spec import About, Analyzer, Input, Sample, Setting
from examples.language import (
    instructions,
    question_answering,
    summarization,
    table_qa,
    translation,
)

ARTICLE = (
    "The Eiffel Tower is 324 metres tall, about the same height as an 81-storey building, and "
    "the tallest structure in Paris. Its base is square, measuring 125 metres on each side. "
    "During its construction, the Eiffel Tower surpassed the Washington Monument to become the "
    "tallest man-made structure in the world, a title it held for 41 years until the Chrysler "
    "Building in New York City was finished in 1930. It was the first structure to reach a "
    "height of 300 metres. Due to the addition of a broadcasting aerial at the top of the tower "
    "in 1957, it is now taller than the Chrysler Building by 5.2 metres. Excluding transmitters, "
    "the Eiffel Tower is the second tallest free-standing structure in France after the Millau "
    "Viaduct."
)
NEWS = (
    "The city council voted on Tuesday to turn the old railway yard by the river into a public "
    "park. The plan includes a playground, a cycling path and a community garden, and replaces "
    "an earlier proposal for an office block that residents had opposed. Work is expected to "
    "start next spring and to take about two years. The council said the project will cost "
    "around 12 million dollars, most of it covered by a national grant for green spaces. Local "
    "shop owners welcomed the decision, saying the park would bring more visitors to the area."
)
AMAZON = (
    "The Amazon rainforest covers much of the Amazon basin of South America. This basin "
    "encompasses 7,000,000 square kilometres, of which 5,500,000 square kilometres are covered "
    "by the rainforest. The region includes territory belonging to nine nations; the majority "
    "of the forest is contained within Brazil, with 60% of the rainforest, followed by Peru "
    "with 13% and Colombia with 10%."
)
PLANETS = """Planet,Moons,Diameter (km)
Mercury,0,4879
Venus,0,12104
Earth,1,12742
Mars,2,6779
Jupiter,95,139820
Saturn,146,116460"""


def max_new_tokens(default: int, maximum: int) -> Setting:
    return Setting(
        "max_new_tokens",
        "Max new tokens",
        default,
        "Upper limit on the length of the generated text, in tokens (word pieces).",
        1,
        maximum,
    )


def beams(default: int, maximum: int) -> Setting:
    return Setting(
        "num_beams",
        "Beams",
        default,
        "Beam search width: how many candidate outputs are kept at each step. 1 = greedy.",
        1,
        maximum,
        advanced=True,
    )


ANALYZERS = (
    Analyzer(
        "language-summarization",
        "Language",
        "Summarization / DistilBART",
        "Condense an English article into a few sentences.",
        summarization.analyze,
        (Input("text", "Article", placeholder="Paste a news-style article", lines=10),),
        (
            Setting(
                "min_length",
                "Min length",
                summarization.DEFAULT_MIN_LENGTH,
                "The summary has at least this many tokens.",
                1,
                summarization.MAX_SUMMARY_TOKENS - 1,
            ),
            Setting(
                "max_length",
                "Max length",
                summarization.DEFAULT_MAX_LENGTH,
                "The summary stops at this many tokens (it may end mid-sentence).",
                2,
                summarization.MAX_SUMMARY_TOKENS,
            ),
            beams(summarization.DEFAULT_NUM_BEAMS, summarization.MAX_BEAMS),
        ),
        "text",
        (summarization.MODEL_ID,),
        About(
            task="summarization",
            summary="Writes a short summary of an English article and reports how much shorter "
            "it is.",
            demonstrates="An encoder-decoder (sequence-to-sequence) transformer: the encoder reads "
            "the whole article, and the decoder writes a new, shorter text token by token while "
            "attending to it. Beam search picks a likely whole summary, not just likely words.",
            how=(
                "Tokenize the article with BART's byte-level BPE, truncated to 1024 tokens.",
                "Encode the article once with the 12-layer encoder.",
                "Decode with beam search between the minimum and maximum length, blocking "
                "repeated 3-grams.",
                "Decode the best beam to text and compare token counts.",
            ),
            architecture="DistilBART: BART-large's 12-layer encoder with a 6-layer decoder "
            "(distilled from 12), fine-tuned on CNN/DailyMail news summaries.",
            parameters="306 M",
            download="~1.2 GB",
            license="Apache-2.0",
            limits="Input is truncated to 1024 tokens (roughly 750 words); later text is not "
            "summarized. Lengths are counted in tokens, not words.",
            limitations="Trained on news, so summaries copy whole sentences from the start of "
            "the article (lead bias). It can merge facts incorrectly; check numbers and names.",
            tips=(
                "Lower the max length to 40 and watch the summary end mid-sentence.",
                "Set beams to 1 (greedy) and compare fluency.",
                "Paste the same article with its first paragraph moved to the end.",
            ),
            links=(
                ("BART paper", "https://arxiv.org/abs/1910.13461"),
                ("Distilled seq2seq paper", "https://arxiv.org/abs/2010.13002"),
            ),
        ),
        samples=(
            Sample("Eiffel Tower", (ARTICLE,)),
            Sample("Council news", (NEWS,)),
        ),
        output_label="Summary",
        keywords=("bart", "cnn", "dailymail", "abstractive", "seq2seq", "beam search"),
    ),
    Analyzer(
        "language-translation",
        "Language",
        "Translation / Opus-MT",
        "Translate English into German, Hebrew, French or Spanish.",
        translation.analyze,
        (Input("text", "English text", placeholder="One or more lines of English", lines=5),),
        (
            Setting(
                "target",
                "Target language",
                translation.DEFAULT_TARGET,
                "Each target language uses its own Opus-MT model.",
                choices=translation.TARGETS,
            ),
            beams(translation.DEFAULT_NUM_BEAMS, translation.MAX_BEAMS),
        ),
        "text",
        tuple(translation.MODEL_IDS.values()),
        About(
            task="translation",
            summary="Translates English text line by line into the chosen language.",
            demonstrates="Neural machine translation with small, dedicated encoder-decoder "
            "models: one model per language pair, trained on the OPUS parallel corpus.",
            how=(
                "Pick the Opus-MT checkpoint for the target language (cached once loaded).",
                "Split the text into lines and tokenize them with the source SentencePiece "
                "model, padding them into one batch.",
                "Generate the translation with beam search.",
                "Decode the target-language pieces back into text.",
            ),
            architecture="MarianMT: a 6-layer encoder and 6-layer decoder transformer "
            "(Transformer-base), trained with the Marian C++ toolkit and converted to PyTorch.",
            parameters="~74–78 M per language pair",
            download="~290 MB per target language",
            license="CC-BY-4.0 (English → German); Apache-2.0 (Hebrew, French, Spanish).",
            limits="Each line is truncated to 512 tokens. Lines are translated independently, "
            "so context does not carry across lines.",
            limitations="Formal/informal address and gender are often guessed (German Sie/du, "
            "Hebrew verb gender). Idioms may be translated literally. Quality varies by pair.",
            tips=(
                "Translate “You are tired.” into Hebrew and French and compare gender and "
                "formality.",
                "Try an idiom such as “It's raining cats and dogs.”",
            ),
            links=(
                ("Opus-MT paper", "https://aclanthology.org/2020.eamt-1.61/"),
                ("MarianMT docs", "https://huggingface.co/docs/transformers/model_doc/marian"),
            ),
        ),
        samples=(
            Sample(
                "Travel phrases",
                ("Where is the train station?\nThe weather is lovely today, so let's walk.",),
            ),
            Sample("Idiom", ("It's raining cats and dogs, so take an umbrella.",)),
        ),
        output_label="Translation",
        keywords=("marian", "opus", "german", "hebrew", "french", "spanish", "mt", "seq2seq"),
    ),
    Analyzer(
        "language-instructions",
        "Language",
        "Instructions / FLAN-T5",
        "Give a small text-to-text model an instruction and read its answer.",
        instructions.analyze,
        (
            Input(
                "text",
                "Instruction",
                placeholder="e.g. translate English to German: The house is wonderful.",
                lines=5,
            ),
        ),
        (
            max_new_tokens(instructions.DEFAULT_MAX_NEW_TOKENS, instructions.MAX_NEW_TOKENS),
            Setting(
                "temperature",
                "Temperature",
                instructions.DEFAULT_TEMPERATURE,
                "0 = deterministic; higher values sample more varied answers.",
                0.0,
                instructions.MAX_TEMPERATURE,
                step=0.1,
            ),
            beams(instructions.DEFAULT_NUM_BEAMS, instructions.MAX_BEAMS),
        ),
        "text",
        (instructions.MODEL_ID,),
        About(
            task="text2text-generation",
            summary="Follows a plain-English instruction: translate, answer, summarize, classify "
            "or reason.",
            demonstrates="Instruction tuning: T5 fine-tuned on more than 1,000 tasks phrased as "
            "instructions, so one model handles new tasks described in words (zero-shot).",
            how=(
                "Tokenize the instruction with T5's SentencePiece tokenizer (it appends </s>).",
                "Encode it once with the encoder.",
                "Decode greedily, with beam search or by sampling at the chosen temperature.",
                "Decode the generated tokens into the answer.",
            ),
            architecture="T5 v1.1 encoder-decoder (8 + 8 layers, gated-GELU) fine-tuned with the "
            "FLAN instruction collection.",
            parameters="77 M",
            download="~300 MB",
            license="Apache-2.0",
            limits="Instructions over 512 tokens are truncated. Answers stop at the max new "
            "tokens setting.",
            limitations="The small model knows few facts and makes arithmetic errors (try the "
            "arithmetic sample); it works best when the answer is in the instruction.",
            tips=(
                "Run the arithmetic sample and check its steps.",
                "Raise the temperature to 1 and run the same instruction twice.",
                "Put the facts in the prompt (“Read the text and answer…”) instead of relying on "
                "memory.",
            ),
            links=(
                ("FLAN-T5 paper", "https://arxiv.org/abs/2210.11416"),
                ("T5 docs", "https://huggingface.co/docs/transformers/model_doc/t5"),
            ),
        ),
        samples=(
            Sample("Translate", ("translate English to German: The house is wonderful.",)),
            Sample(
                "Question with context",
                (
                    "Read the text and answer the question.\nText: Marie Curie was a physicist "
                    "and chemist who won two Nobel Prizes, in 1903 and 1911.\nQuestion: How many "
                    "Nobel Prizes did Marie Curie win?",
                ),
            ),
            Sample(
                "Summarize",
                (
                    "Summarize: The city council met on Tuesday and voted to build a new park "
                    "near the river. Construction starts in spring and will cost two million "
                    "dollars.",
                ),
            ),
            Sample(
                "Classify",
                (
                    "Is this review positive or negative? The food was cold and the waiter was "
                    "rude.",
                ),
            ),
            Sample(
                "Reasoning",
                ("If it is raining, the street is wet. It is raining. Is the street wet?",),
            ),
            Sample(
                "Arithmetic (hard)",
                (
                    "Roger has 5 tennis balls. He buys 2 more cans of tennis balls. Each can has "
                    "3 tennis balls. How many tennis balls does he have now? Let's think step by "
                    "step.",
                ),
            ),
        ),
        output_label="Answer",
        keywords=("t5", "flan", "instruction tuning", "zero-shot", "text-to-text", "seq2seq"),
    ),
    Analyzer(
        "language-question-answering",
        "Language",
        "Question answering / DistilBERT",
        "Find the answer to a question inside a passage.",
        question_answering.analyze,
        (
            Input("text", "Context", placeholder="A passage that contains the answer", lines=8),
            Input("text", "Question", placeholder="Ask about the passage", lines=2),
        ),
        (
            Setting(
                "max_answer_tokens",
                "Max answer tokens",
                question_answering.DEFAULT_MAX_ANSWER_TOKENS,
                "Longest answer span considered, in tokens.",
                1,
                question_answering.MAX_ANSWER_TOKENS,
                advanced=True,
            ),
        ),
        "highlight",
        (question_answering.MODEL_ID,),
        About(
            task="question-answering",
            summary="Highlights the part of the passage that answers the question.",
            demonstrates="Extractive QA: the model does not write text; it scores every context "
            "token as a possible start and end of the answer (start/end logits), and the best "
            "span is copied out of the passage.",
            how=(
                "Tokenize question and context together as one pair: [CLS] question [SEP] "
                "context [SEP].",
                "Run DistilBERT to get a start logit and an end logit for every token.",
                "Softmax each into probabilities and score every span as P(start) × P(end).",
                "Keep the best span inside the context that is not too long, and map its tokens "
                "back to characters.",
            ),
            architecture="DistilBERT (6-layer encoder, cased) with a span-prediction head, "
            "distilled and fine-tuned on SQuAD v1.1.",
            parameters="65 M",
            download="~250 MB",
            license="Apache-2.0",
            limits="Question plus context must fit in 512 tokens; a longer context is cut and "
            "answers past the cut cannot be found.",
            limitations="Always returns some span, even when the passage has no answer (SQuAD "
            "v1.1 has no unanswerable questions); a low score is the warning sign.",
            tips=(
                "Ask something the passage does not mention and check the score.",
                "Ask “How large is the basin?” and see which number it picks.",
            ),
            links=(
                ("SQuAD paper", "https://arxiv.org/abs/1606.05250"),
                ("DistilBERT paper", "https://arxiv.org/abs/1910.01108"),
            ),
        ),
        samples=(
            Sample("Amazon: country", (AMAZON, "Which country contains most of the rainforest?")),
            Sample("Amazon: size", (AMAZON, "How large is the Amazon basin?")),
            Sample("Eiffel Tower", (ARTICLE, "When was the Chrysler Building finished?")),
        ),
        output_label="Answer",
        keywords=("squad", "extractive", "reading comprehension", "span", "start end logits"),
    ),
    Analyzer(
        "language-table-qa",
        "Language",
        "Table QA / TAPAS",
        "Ask a question about a small table; the model picks cells and an operation.",
        table_qa.analyze,
        (
            Input("table", "Table", headers=("Planet", "Moons", "Diameter (km)")),
            Input("text", "Question", placeholder="e.g. Which planet has the most moons?", lines=2),
        ),
        (),
        "text",
        (table_qa.MODEL_ID,),
        About(
            task="table-question-answering",
            summary="Answers a question about a table by selecting cells and, if needed, "
            "counting, summing or averaging them.",
            demonstrates="Transformers on structured data: TAPAS flattens the table into tokens "
            "and adds row, column and numeric-rank embeddings, then predicts which cells answer "
            "the question and which aggregation (NONE, SUM, AVERAGE, COUNT) to apply.",
            how=(
                "Flatten question and table into one token sequence with row/column/rank ids.",
                "Run the BERT encoder.",
                "Score each cell as part of the answer (cell selection head) and classify the "
                "aggregation operator.",
                "Keep cells with probability above 0.5 and apply the operator to them.",
            ),
            architecture="TAPAS base: a 12-layer BERT encoder with extra table position "
            "embeddings, a cell-selection head and an aggregation head, fine-tuned on "
            "WikiTableQuestions (WTQ).",
            parameters="111 M",
            download="~420 MB",
            license="Apache-2.0",
            limits="Question plus flattened table must fit in 512 tokens; rows that do not fit "
            "are dropped. All cells are read as text; numbers are recognised from it.",
            limitations="Often picks the wrong operator (e.g. COUNT for a total) or extra cells; "
            "it cannot do arithmetic beyond one SUM, AVERAGE or COUNT over cells.",
            tips=(
                "Ask “How many planets have no moons?” to see COUNT.",
                "Ask for a total and check whether it chooses SUM.",
                "Edit a value in the table and ask again.",
            ),
            links=(
                ("TAPAS paper", "https://arxiv.org/abs/2004.02349"),
                ("TAPAS docs", "https://huggingface.co/docs/transformers/model_doc/tapas"),
            ),
        ),
        samples=(
            Sample("Most moons", (PLANETS, "Which planet has the most moons?")),
            Sample("Count", (PLANETS, "How many planets have no moons?")),
            Sample("Lookup", (PLANETS, "What is the diameter of Mars?")),
        ),
        output_label="Answer",
        keywords=("tapas", "wtq", "table", "csv", "aggregation", "structured data"),
    ),
)
