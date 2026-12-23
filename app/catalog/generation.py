"""Catalog entries for the Generation group."""

from __future__ import annotations

from app.spec import About, Analyzer, Input, Sample, Setting
from examples.generation import chat, model_size, story


def max_new_tokens(default: int, maximum: int) -> Setting:
    return Setting(
        "max_new_tokens",
        "Max new tokens",
        default,
        "How many tokens (word pieces) the model may add.",
        1,
        maximum,
    )


def temperature(default: float, maximum: float, minimum: float = 0.0) -> Setting:
    note = "0 = greedy (always the most likely token). " if minimum == 0 else ""
    return Setting(
        "temperature",
        "Temperature",
        default,
        f"{note}Lower is safer and more repetitive; higher is more surprising.",
        minimum,
        maximum,
        step=0.05,
    )


def seed(default: int, maximum: int) -> Setting:
    return Setting(
        "seed",
        "Seed",
        default,
        "Fixes the random draws: the same seed and settings give the same text.",
        0,
        maximum,
        step=1,
    )


SMOLLM2_LINKS = (
    ("SmolLM2 paper", "https://arxiv.org/abs/2502.02737"),
    ("Chat templates docs", "https://huggingface.co/docs/transformers/chat_templating"),
)

ANALYZERS = (
    Analyzer(
        "generation-story",
        "Generation",
        "Story / GPT-2",
        "Continue a prompt with GPT-2 and tune the sampling knobs.",
        story.analyze,
        (Input("text", "Prompt", placeholder="The start of a story", lines=4),),
        (
            max_new_tokens(story.DEFAULT_MAX_NEW_TOKENS, story.MAX_NEW_TOKENS),
            temperature(story.DEFAULT_TEMPERATURE, story.MAX_TEMPERATURE, minimum=0.05),
            Setting(
                "top_k",
                "Top-k",
                story.DEFAULT_TOP_K,
                "Sample only from the k most likely next tokens; 0 turns this off.",
                0,
                story.MAX_TOP_K,
            ),
            Setting(
                "top_p",
                "Top-p",
                story.DEFAULT_TOP_P,
                "Nucleus sampling: keep the most likely tokens until their probabilities add "
                "up to p.",
                0.05,
                1.0,
                step=0.05,
            ),
            seed(story.DEFAULT_SEED, story.MAX_SEED),
            Setting(
                "repetition_penalty",
                "Repetition penalty",
                story.DEFAULT_REPETITION_PENALTY,
                "Above 1 makes tokens that already appeared less likely; 1 = off.",
                1.0,
                story.MAX_REPETITION_PENALTY,
                step=0.05,
                advanced=True,
            ),
        ),
        "text",
        (story.MODEL_ID,),
        About(
            task="text-generation",
            summary="Writes a continuation of your prompt, one sampled token at a time.",
            demonstrates="Autoregressive (causal) language modelling and decoding strategies: "
            "the model only gives next-token probabilities; temperature, top-k, top-p and "
            "repetition penalty decide which token is actually picked.",
            how=(
                "Tokenize the prompt with GPT-2's byte-level BPE.",
                "Fix the random seed.",
                "Repeat: predict next-token logits, apply repetition penalty and temperature, "
                "filter with top-k and top-p, and sample one token.",
                "Stop at the token limit or the end-of-text token and decode prompt + "
                "continuation.",
            ),
            architecture="GPT-2 small: a 12-layer decoder-only transformer trained to predict "
            "the next token on WebText (8 million web pages).",
            parameters="124 M",
            download="~550 MB",
            license="MIT",
            limits="Prompt plus new tokens must fit in GPT-2's 1024-token context.",
            limitations="Text drifts off topic, invents facts and can reproduce biases and "
            "offensive language from web text. It was not trained to follow instructions.",
            tips=(
                "Set the temperature to 0.2, then 1.5, keeping the seed fixed.",
                "Set top-k to 1: sampling becomes greedy and often loops.",
                "Set the repetition penalty to 1 and look for repeated phrases.",
                "Change only the seed to get a different story with the same settings.",
            ),
            links=(
                (
                    "GPT-2 paper",
                    "https://cdn.openai.com/better-language-models/language_models_are_"
                    "unsupervised_multitask_learners.pdf",
                ),
                ("How to generate (blog)", "https://huggingface.co/blog/how-to-generate"),
                ("Nucleus sampling paper", "https://arxiv.org/abs/1904.09751"),
            ),
        ),
        samples=(
            Sample("Robot", ("Once upon a time, a small robot found a door in the forest.",)),
            Sample("Mystery", ("The letter arrived on a rainy Tuesday, with no return address.",)),
            Sample("Science news", ("Scientists announced today that they have discovered",)),
        ),
        output_label="Story",
        keywords=("gpt2", "sampling", "temperature", "top-k", "top-p", "nucleus", "causal lm"),
    ),
    Analyzer(
        "generation-chat",
        "Generation",
        "Chat / SmolLM2",
        "Ask a small instruction-tuned model a question, with your own system prompt.",
        chat.analyze,
        (Input("text", "Message", placeholder="Ask the assistant something", lines=4),),
        (
            Setting(
                "system_prompt",
                "System prompt",
                chat.DEFAULT_SYSTEM_PROMPT,
                "Instructions that set the assistant's role and style for the whole chat.",
            ),
            max_new_tokens(chat.DEFAULT_MAX_NEW_TOKENS, chat.MAX_NEW_TOKENS),
            temperature(chat.DEFAULT_TEMPERATURE, chat.MAX_TEMPERATURE),
            seed(chat.DEFAULT_SEED, chat.MAX_SEED),
        ),
        "text",
        (chat.MODEL_ID,),
        About(
            task="text-generation",
            summary="Answers one message as an assistant, following the system prompt.",
            demonstrates="Chat templates: an instruction-tuned model only sees one long token "
            "sequence, so the system and user turns are wrapped in the special tokens it was "
            "fine-tuned on (<|im_start|>, <|im_end|>), and generation stops at end of turn.",
            how=(
                "Build the messages list: system prompt, then the user message.",
                "Render it with the tokenizer's chat template, adding the assistant header.",
                "Tokenize without adding extra special tokens.",
                "Generate until <|im_end|> or the token limit, then decode only the new tokens.",
            ),
            architecture="SmolLM2-360M: a 32-layer decoder-only transformer (Llama-style, "
            "grouped-query attention), pre-trained on 4 trillion tokens and instruction-tuned "
            "with SFT and DPO.",
            parameters="362 M",
            download="~690 MB",
            license="Apache-2.0",
            limits="8192-token context for system prompt, message and reply. Replies stop at "
            "the max new tokens setting.",
            limitations="Small model: confident factual mistakes, weak arithmetic and loops at "
            "temperature 0. English only. No memory between runs (one turn per call).",
            tips=(
                "Change the system prompt to “You are a pirate.” and ask the same question.",
                "Set the temperature to 0 and look for repetition.",
                "Ask the same question with two seeds.",
            ),
            links=SMOLLM2_LINKS,
        ),
        samples=(
            Sample("Cooking tips", ("Give me three tips for learning to cook.",)),
            Sample("Explain", ("Explain what a transformer neural network is in two sentences.",)),
            Sample("Email", ("Write a short, polite email asking to move a meeting to Friday.",)),
        ),
        output_label="Reply",
        keywords=("smollm", "chat template", "instruct", "assistant", "system prompt", "chatml"),
    ),
    Analyzer(
        "generation-model-size",
        "Generation",
        "Model size / SmolLM2 135M vs 360M",
        "Run the same prompt through two sizes of one model and compare speed and answers.",
        model_size.analyze,
        (Input("text", "Prompt", placeholder="A question for both models", lines=3),),
        (max_new_tokens(model_size.DEFAULT_MAX_NEW_TOKENS, model_size.MAX_NEW_TOKENS),),
        "table",
        model_size.MODEL_IDS,
        About(
            task="text-generation",
            summary="Answers one prompt with SmolLM2-135M and SmolLM2-360M and tabulates "
            "parameters, time, tokens per second and replies.",
            demonstrates="Scaling: the same architecture and training recipe at two sizes. "
            "More parameters usually means better answers but more memory and slower tokens.",
            how=(
                "Load the 135M model, apply the chat template and generate greedily after a "
                "one-token warm-up.",
                "Time the generation and count parameters and new tokens.",
                "Free the model and repeat with the 360M model.",
                "Put both rows in a table.",
            ),
            architecture="SmolLM2: decoder-only transformers (Llama-style); 135M has 30 layers, "
            "360M has 32 wider layers. Both are instruction-tuned.",
            parameters="135 M and 362 M",
            download="~260 MB + ~690 MB",
            license="Apache-2.0",
            limits="Greedy decoding with the same max new tokens for both; replies may stop "
            "mid-sentence at the limit.",
            limitations="Timings depend on the hardware and on other work on the GPU; small "
            "models may not show a large speed gap on a GPU. One prompt is not a benchmark.",
            tips=(
                "Ask a factual question and compare correctness.",
                "Raise max new tokens to 200 and compare tokens per second.",
            ),
            links=SMOLLM2_LINKS,
        ),
        samples=(
            Sample("Why is the sky blue?", ("Explain why the sky is blue in two sentences.",)),
            Sample("Fact", ("What is the largest planet in the solar system?",)),
            Sample("Poem", ("Write a four-line poem about autumn.",)),
        ),
        output_label="Comparison",
        keywords=("smollm", "scaling", "parameters", "speed", "tokens per second", "benchmark"),
    ),
)
