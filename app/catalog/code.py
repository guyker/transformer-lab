"""Catalog entries for the Code group."""

from __future__ import annotations

from app.spec import About, Analyzer, Input, Sample, Setting
from examples.code import completion, language_id

PYTHON_SAMPLE = "def is_palindrome(word):\n    return word == word[::-1]\n"
GO_SAMPLE = 'package main\n\nimport "fmt"\n\nfunc main() {\n    fmt.Println("hello")\n}\n'
RUBY_SAMPLE = 'class Greeter\n  def greet(name)\n    puts "Hello, #{name}"\n  end\nend\n'

ANALYZERS: tuple[Analyzer, ...] = (
    Analyzer(
        "code-language-id",
        "Code",
        "Language ID / CodeBERTa",
        "Identify the programming language of a snippet.",
        language_id.analyze,
        (Input("text", "Code", placeholder="Paste a code snippet", lines=8),),
        (
            Setting(
                "top_k",
                "Top-k labels",
                language_id.DEFAULT_TOP_K,
                "Languages to show.",
                1,
                language_id.LANGUAGE_COUNT,
            ),
        ),
        "labels",
        (language_id.MODEL_ID,),
        About(
            task="text-classification",
            summary="Names the language of a code snippet: Go, Java, JavaScript, PHP, Python "
            "or Ruby.",
            demonstrates="Transformers read code as text: a tokenizer learned on source code "
            "and a model pre-trained on GitHub, then a small classification head.",
            how=(
                "Tokenize the snippet with CodeBERTa's byte-level BPE (whitespace kept).",
                "Run the RoBERTa-style encoder and softmax six language logits.",
            ),
            architecture="CodeBERTa small: a 6-layer RoBERTa encoder pre-trained on "
            "CodeSearchNet, with a 6-way classification head.",
            parameters="83 M",
            download="~330 MB",
            license="Not stated on the model card; check before commercial use.",
            limits="Up to 512 tokens; only six languages.",
            limitations="Code in other languages (C#, C++, Rust) is forced into one of the six. "
            "Very short snippets are ambiguous.",
            tips=("Paste C# or TypeScript and see which language it is mistaken for.",),
            links=(
                ("CodeSearchNet", "https://github.com/github/CodeSearchNet"),
                ("Model card", "https://huggingface.co/huggingface/CodeBERTa-language-id"),
            ),
        ),
        samples=(
            Sample("Python", (PYTHON_SAMPLE,)),
            Sample("Go", (GO_SAMPLE,)),
            Sample("Ruby", (RUBY_SAMPLE,)),
        ),
        output_label="Language",
        keywords=("programming language", "source code", "github"),
    ),
    Analyzer(
        "code-completion",
        "Code",
        "Code completion / CodeGen",
        "Complete a Python function from its signature or docstring.",
        completion.analyze,
        (Input("text", "Code prompt", placeholder="def fibonacci(n):", lines=8),),
        (
            Setting(
                "max_new_tokens",
                "New tokens",
                completion.DEFAULT_MAX_NEW_TOKENS,
                "Upper limit on generated tokens.",
                1,
                completion.MAX_NEW_TOKENS,
            ),
            Setting(
                "temperature",
                "Temperature",
                completion.DEFAULT_TEMPERATURE,
                "0 = always the most likely token; higher = more varied code.",
                0.0,
                2.0,
                step=0.1,
            ),
            Setting(
                "seed",
                "Seed",
                completion.DEFAULT_SEED,
                "Repeat a sampled completion exactly (temperature above 0).",
                0,
                9999,
                advanced=True,
            ),
        ),
        "text",
        (completion.MODEL_ID,),
        About(
            task="text-generation",
            summary="Continues Python code: write a signature or a docstring and it writes the "
            "body.",
            demonstrates="Causal language modelling on code: predict the next token from "
            "everything before it, append it, repeat.",
            how=(
                "Tokenize the prompt.",
                "Generate new tokens one at a time, greedily or by sampling.",
                "Decode only the new tokens and stop at the next top-level statement.",
            ),
            architecture="CodeGen mono: a 20-layer decoder-only transformer trained on natural "
            "language, then multilingual code, then Python.",
            parameters="356 M",
            download="~800 MB",
            license="BSD-3-Clause",
            limits="Up to 256 new tokens; the prompt plus output must fit in 2,048 tokens.",
            limitations="The code is plausible, not verified: it may be wrong, insecure or copy "
            "training data. Always read and test it.",
            tips=(
                "Write a precise docstring before the body and compare with a bare signature.",
                "Raise the temperature and change the seed to see alternatives.",
            ),
            links=(("CodeGen paper", "https://arxiv.org/abs/2203.13474"),),
        ),
        samples=(
            Sample("Fibonacci", ("def fibonacci(n):",)),
            Sample(
                "From a docstring",
                ('def count_vowels(text):\n    """Return how many vowels are in text."""\n',),
            ),
        ),
        output_label="Completion",
        keywords=("codegen", "autocomplete", "python", "causal lm"),
    ),
)
