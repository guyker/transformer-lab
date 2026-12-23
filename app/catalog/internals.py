"""Catalog entries for the Under the hood group."""

from __future__ import annotations

from app.spec import About, Analyzer, Input, Sample, Setting
from examples.internals import (
    attention,
    embedding_map,
    next_token,
    sampling,
    similarity,
    tokenizer,
)

GROUP = "Under the hood"
PROMPT = Input("text", "Prompt", placeholder="The capital of France is", lines=3)
GPT2_ARCHITECTURE = (
    "GPT-2 small: a 12-layer decoder-only transformer with a 50,257-token BPE vocabulary."
)
MINILM_ARCHITECTURE = (
    "all-MiniLM-L6-v2: a 6-layer MiniLM encoder (384-dimensional) fine-tuned with a contrastive "
    "objective on over 1 billion sentence pairs; mean pooling + L2 normalisation."
)
GPT2_LINKS = (
    (
        "GPT-2 paper",
        "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf",
    ),
)
SBERT_LINKS = (
    ("Sentence-BERT paper", "https://arxiv.org/abs/1908.10084"),
    ("MiniLM paper", "https://arxiv.org/abs/2002.10957"),
)

ANALYZERS = (
    Analyzer(
        "internals-next-token",
        GROUP,
        "Next-token probabilities / GPT-2",
        "See the probability GPT-2 gives each candidate next token.",
        next_token.analyze,
        (PROMPT,),
        (
            Setting(
                "top_k",
                "Top-k tokens",
                next_token.DEFAULT_TOP_K,
                "Most likely next tokens to show.",
                1,
                next_token.MAX_TOP_K,
            ),
        ),
        "labels",
        (next_token.MODEL_ID,),
        About(
            task="text-generation",
            summary="Shows the most likely next tokens after your prompt and their probabilities.",
            demonstrates="What a language model really outputs: not a word, but one score "
            "(logit) for every one of its 50,257 tokens, turned into a probability distribution "
            "by a softmax. Generation is just picking from this list again and again.",
            how=(
                "Tokenize the prompt with GPT-2's byte-pair encoding.",
                "Run the model and take the logits at the last position.",
                "Softmax the 50,257 logits into probabilities.",
                "Show the top-k tokens; “␣” marks a leading space inside a token.",
            ),
            architecture=GPT2_ARCHITECTURE,
            parameters="124 M",
            download="~550 MB",
            license="MIT",
            limits=f"Prompts longer than {next_token.MAX_PROMPT_TOKENS} tokens keep only their "
            "last tokens.",
            limitations="GPT-2 (2019) is small and trained on web text up to 2019: it often "
            "prefers generic continuations (“ the”) over facts and reflects biases of its data.",
            tips=(
                "Compare “The capital of France is” with the same prompt ending in a space.",
                "Add one word of context and watch the distribution sharpen.",
            ),
            links=GPT2_LINKS,
        ),
        samples=(
            Sample("Capital of France", ("The capital of France is",)),
            Sample("Story opening", ("Once upon a time, there was a",)),
            Sample("Code", ("for i in range(",)),
        ),
        output_label="Next token",
        keywords=("logits", "softmax", "probability", "language model", "gpt2"),
    ),
    Analyzer(
        "internals-tokenizer",
        GROUP,
        "Tokenizer explorer / BPE, WordPiece, SentencePiece",
        "See how four tokenizers cut the same text into tokens and ids.",
        tokenizer.analyze,
        (Input("text", "Text", placeholder="Tokenizers aren't magic.", lines=4),),
        (
            Setting(
                "tokenizer",
                "Tokenizer",
                tokenizer.DEFAULT_TOKENIZER,
                "Which model's tokenizer to use. Only the tokenizer files are downloaded.",
                choices=tuple(tokenizer.TOKENIZERS),
            ),
        ),
        "table",
        tuple(tokenizer.TOKENIZERS.values()),
        About(
            task="text-generation",
            summary="Lists every token, its id and the characters it covers, for GPT-2, BERT, "
            "Qwen2.5 or T5.",
            demonstrates="Tokenization: models never see characters or words, only ids from a "
            "fixed vocabulary of sub-word pieces. The algorithm (BPE, WordPiece, SentencePiece) "
            "and vocabulary size decide how text is cut.",
            how=(
                "Load only the chosen tokenizer (vocabulary and merge rules).",
                "Encode the text with special tokens and character offsets.",
                "List each token, its id and the original characters it came from.",
                "Count tokens and characters per token.",
            ),
            architecture="No neural network runs: GPT-2 byte-level BPE (50k), BERT-uncased "
            "WordPiece (30k), Qwen2.5 byte-level BPE (151k) and T5 SentencePiece unigram (32k).",
            parameters="None (tokenizers only; no model weights are loaded)",
            download="~1–12 MB per tokenizer",
            license="GPT-2: MIT; BERT, Qwen2.5 and T5: Apache-2.0",
            limits=f"Up to {tokenizer.MAX_CHARACTERS:,} characters.",
            limitations="Token counts differ between tokenizers, so a model's context limit "
            "means different amounts of text. BERT-uncased lowercases and strips accents; T5 "
            "drops line breaks and maps characters it lacks (e.g. curly braces) to <unk>.",
            tips=(
                "Tokenize the same sentence with all four and compare the characters per token.",
                "Try a long rare word, an emoji, or text in another language.",
                "Add or remove a space before a word with GPT-2 and see the id change.",
            ),
            links=(
                ("BPE paper", "https://arxiv.org/abs/1508.07909"),
                ("SentencePiece paper", "https://arxiv.org/abs/1808.06226"),
                (
                    "Tokenizers summary",
                    "https://huggingface.co/docs/transformers/tokenizer_summary",
                ),
            ),
        ),
        samples=(
            Sample(
                "Contractions and rare words", ("Tokenizers aren't magic: unbelievably simple!",)
            ),
            Sample("Code", ("def add(a, b):\n    return a + b",)),
            Sample("Multilingual", ("Hello! Bonjour! Привет! こんにちは! 🙂",)),
        ),
        output_label="Tokens",
        keywords=("tokens", "bpe", "wordpiece", "sentencepiece", "vocabulary", "qwen", "t5"),
    ),
    Analyzer(
        "internals-sampling",
        GROUP,
        "Sampling playground / GPT-2",
        "See how temperature, top-k and top-p reshape the next-token distribution.",
        sampling.analyze,
        (PROMPT,),
        (
            Setting(
                "temperature",
                "Temperature",
                sampling.DEFAULT_TEMPERATURE,
                "Below 1 sharpens the distribution, above 1 flattens it.",
                sampling.MIN_TEMPERATURE,
                sampling.MAX_TEMPERATURE,
                step=0.05,
            ),
            Setting(
                "top_k",
                "Top-k",
                sampling.DEFAULT_TOP_K,
                "Keep only the k most likely tokens; 0 switches top-k off.",
                0,
                sampling.MAX_TOP_K,
            ),
            Setting(
                "top_p",
                "Top-p (nucleus)",
                sampling.DEFAULT_TOP_P,
                "Keep the smallest set of tokens whose probability adds up to p; 1 turns it off.",
                0.01,
                1.0,
                step=0.01,
            ),
            Setting(
                "rows",
                "Rows shown",
                sampling.DEFAULT_ROWS,
                "Most likely tokens to list in the table.",
                1,
                sampling.MAX_ROWS,
                advanced=True,
            ),
        ),
        "table",
        (sampling.MODEL_ID,),
        About(
            task="text-generation",
            summary="Shows GPT-2's next-token distribution before and after each sampling "
            "filter, the way model.generate applies them.",
            demonstrates="Decoding strategies: the model only produces probabilities; "
            "temperature, top-k and top-p decide how adventurous the sampled text is.",
            how=(
                "Run GPT-2 on the prompt and take the last position's logits.",
                "Divide the logits by the temperature and softmax them.",
                "Keep the top-k tokens.",
                "Keep the smallest set of the remaining tokens whose probability reaches top-p.",
                "Renormalise the survivors: sampling would draw the next token from them.",
            ),
            architecture=GPT2_ARCHITECTURE,
            parameters="124 M",
            download="~550 MB",
            license="MIT",
            limits=f"Prompts longer than {sampling.MAX_PROMPT_TOKENS} tokens keep only their "
            f"last tokens; the table lists up to {sampling.MAX_ROWS} tokens.",
            limitations="Shows a single step; in real generation the distribution changes after "
            "every sampled token. GPT-2 is small and dated.",
            tips=(
                "Set temperature to 0.1, then 1.5, and compare the “after temperature” column.",
                "Set top-p to 1 and top-k to 0 to sample from the whole vocabulary.",
                "Use a prompt with an obvious continuation and watch top-p keep a single token.",
            ),
            links=(
                ("Nucleus sampling paper", "https://arxiv.org/abs/1904.09751"),
                ("How to generate", "https://huggingface.co/blog/how-to-generate"),
            ),
        ),
        samples=(
            Sample("Story opening", ("Once upon a time",)),
            Sample("Open-ended", ("My favourite food is",)),
            Sample("Almost certain", ("The United States of",)),
        ),
        output_label="Distribution",
        keywords=("temperature", "top-k", "top-p", "nucleus", "decoding", "gpt2"),
    ),
    Analyzer(
        "internals-similarity",
        GROUP,
        "Sentence similarity / MiniLM",
        "Rank sentences by meaning, not shared words, with sentence embeddings.",
        similarity.analyze,
        (
            Input("text", "Query", placeholder="How do I reset my password?", lines=1),
            Input(
                "text",
                "Candidate sentences (one per line)",
                placeholder="I forgot my login details\nWhere is the train station?",
                lines=6,
            ),
        ),
        (),
        "table",
        (similarity.MODEL_ID,),
        About(
            task="sentence-similarity",
            summary="Embeds a query and candidate sentences and ranks the candidates by cosine "
            "similarity.",
            demonstrates="Sentence embeddings: one vector per sentence, so that meaning becomes "
            "geometry. Similar meaning, even with different words, means a small angle.",
            how=(
                "Tokenize the query and candidates together, padded to one batch.",
                "Run the MiniLM encoder to get one vector per token.",
                "Mean-pool the token vectors, ignoring padding, and L2-normalise.",
                "Dot products of unit vectors give cosine similarities; sort them.",
            ),
            architecture=MINILM_ARCHITECTURE,
            parameters="23 M",
            download="~90 MB",
            license="Apache-2.0",
            limits=f"Up to {similarity.MAX_CANDIDATES} candidates; each sentence is truncated "
            f"to {similarity.MAX_TOKENS} word pieces.",
            limitations="English only. Similarity is topical, not logical: “I love it” and "
            "“I don't love it” score as very similar. Scores are relative; there is no "
            "universal threshold.",
            tips=(
                "Add a candidate that shares words with the query but means something else.",
                "Add a negated version of the best match and compare its score.",
            ),
            links=SBERT_LINKS,
        ),
        samples=(
            Sample(
                "Password help",
                (
                    "How do I reset my password?",
                    "I forgot my login details\nWhere is the nearest train station?\n"
                    "Change your password in account settings\nThe weather is lovely today\n"
                    "My account is locked",
                ),
            ),
            Sample(
                "Same words, different meaning",
                (
                    "The bank raised interest rates.",
                    "The river bank was covered in flowers.\n"
                    "The central bank increased borrowing costs.\n"
                    "Interest in the band rose after the concert.",
                ),
            ),
        ),
        output_label="Ranking",
        keywords=("embeddings", "cosine", "semantic search", "sentence transformers"),
    ),
    Analyzer(
        "internals-attention",
        GROUP,
        "Attention map / BERT",
        "Draw which tokens each token attends to, for any layer and head.",
        attention.analyze,
        (
            Input(
                "text",
                "Sentence",
                placeholder="The cat sat on the mat because it was tired.",
                lines=2,
            ),
        ),
        (
            Setting(
                "layer",
                "Layer",
                attention.DEFAULT_LAYER,
                "Which of the 12 layers to show (1 = closest to the input).",
                1,
                attention.LAYERS,
            ),
            Setting(
                "head",
                "Head",
                attention.DEFAULT_HEAD,
                "Which of the 12 attention heads to show; 0 averages all heads.",
                0,
                attention.HEADS,
            ),
        ),
        "image",
        (attention.MODEL_ID,),
        About(
            task="feature-extraction",
            summary="Draws one self-attention matrix of BERT as a heatmap: rows are tokens "
            "that look, columns are tokens they look at.",
            demonstrates="Self-attention: every token builds its next representation as a "
            "weighted mix of all tokens, and each head learns its own mixing pattern "
            "(previous word, next word, [SEP], related words).",
            how=(
                "Tokenize the text with WordPiece and add [CLS] / [SEP].",
                "Run BERT with output_attentions=True (eager attention).",
                "Pick one layer and one head (or the average of all heads).",
                "Colour each cell by its weight, scaled per row, and label the axes with tokens.",
            ),
            architecture="BERT-base-uncased: a 12-layer transformer encoder with 12 attention "
            "heads per layer.",
            parameters="110 M",
            download="~440 MB",
            license="Apache-2.0",
            limits=f"Up to {attention.MAX_TOKENS} tokens including [CLS] and [SEP]; longer "
            "text is truncated so the grid stays readable.",
            limitations="Attention weights show where information is mixed from, not why the "
            "model decides something; they are not a faithful explanation on their own. Many "
            "heads mostly attend to [SEP] or [CLS] as a “no-op”.",
            tips=(
                "Step through the layers with Head = 0 and watch the pattern change.",
                "Find a head where “it” attends to the noun it refers to.",
                "Look for heads that attend to the previous or next token.",
            ),
            links=(
                ("BERT paper", "https://arxiv.org/abs/1810.04805"),
                ("What does BERT look at?", "https://arxiv.org/abs/1906.04341"),
            ),
        ),
        samples=(
            Sample("Pronoun", ("The cat sat on the mat because it was tired.",)),
            Sample("Long-range link", ("The keys to the cabinet in the hall are on the table.",)),
        ),
        output_label="Attention map",
        keywords=("attention", "heads", "layers", "heatmap", "bertviz", "interpretability"),
    ),
    Analyzer(
        "internals-embedding-map",
        GROUP,
        "Embedding map / MiniLM + PCA",
        "Plot words or sentences in 2-D so that similar meanings cluster.",
        embedding_map.analyze,
        (
            Input(
                "text",
                "Words or sentences (one per line, optional “group: text”)",
                placeholder="fruit: apple\nfruit: banana\nanimal: dog\nanimal: cat",
                lines=10,
            ),
        ),
        (),
        "scatterplot",
        (embedding_map.MODEL_ID,),
        About(
            task="feature-extraction",
            summary="Embeds each line as a 384-dimensional vector and projects the vectors to "
            "2-D with PCA for a scatter plot.",
            demonstrates="Embedding space: meaning becomes position, so related items end up "
            "near each other, and PCA lets us look at a 384-D space from its most informative "
            "angle.",
            how=(
                "Split the input into lines and optional “group:” prefixes.",
                "Embed each line with MiniLM (mean pooling + L2 normalisation).",
                "Centre the vectors and take the top two principal components with an SVD.",
                "Plot one point per line, coloured by group.",
            ),
            architecture=MINILM_ARCHITECTURE,
            parameters="23 M",
            download="~90 MB",
            license="Apache-2.0",
            limits=f"{embedding_map.MIN_ITEMS} to {embedding_map.MAX_ITEMS} lines; each is "
            f"truncated to {embedding_map.MAX_TOKENS} word pieces. Text before a colon "
            f"(up to {embedding_map.MAX_GROUP_CHARACTERS} characters) is read as a group name.",
            limitations="Two dimensions keep only part of the variance (shown in the summary), "
            "so points that look close may be far apart in the full space. PCA axes have no "
            "fixed meaning and change with every input.",
            tips=(
                "Add an item that belongs to two groups (e.g. “jaguar”) and see where it lands.",
                "Plot short sentences about different topics instead of single words.",
            ),
            links=(
                *SBERT_LINKS,
                ("PCA explained", "https://en.wikipedia.org/wiki/Principal_component_analysis"),
            ),
        ),
        samples=(
            Sample(
                "Fruit, animals, vehicles",
                (
                    "fruit: apple\nfruit: banana\nfruit: cherry\nfruit: mango\n"
                    "animal: dog\nanimal: cat\nanimal: horse\nanimal: rabbit\n"
                    "vehicle: car\nvehicle: bicycle\nvehicle: train\nvehicle: airplane",
                ),
            ),
            Sample(
                "Sentences by topic",
                (
                    "sport: The striker scored in the final minute.\n"
                    "sport: She won the marathon in record time.\n"
                    "sport: The team lost the championship game.\n"
                    "cooking: Simmer the sauce for ten minutes.\n"
                    "cooking: Knead the dough until it is smooth.\n"
                    "cooking: Season the soup with salt and pepper.\n"
                    "finance: The stock market fell sharply today.\n"
                    "finance: Interest rates rose again this quarter.\n"
                    "finance: The company reported record profits.",
                ),
            ),
        ),
        output_label="Embedding map",
        keywords=("embeddings", "pca", "scatter", "vector space", "clusters"),
        plot=("x", "y", "group"),
    ),
)
