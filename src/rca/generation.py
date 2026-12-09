"""Greedy generation of the next line, and exact match.

AI-written (Claude Code, 20 Nov 2026), disclosed in the AI-use log.
greedy_continuation and first_line added 9 Dec 2026, also AI-written, so
runs can save the raw greedy text (for CrossCodeEval-style post-processing
later) as well as its first line.
"""

import torch


def greedy_continuation(model, tokenizer, prompt: str, max_new_tokens: int = 48) -> str:
    """Greedily continue `prompt` for max_new_tokens and return the raw text.

    Generation always runs for max_new_tokens (no stop string), which is
    simpler than stopping criteria and cheap at this length.
    """
    enc = tokenizer(prompt, return_tensors="pt").to(model.device)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad,
        )
    return tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def first_line(text: str) -> str:
    """The text up to, not including, the first newline."""
    return text.split("\n", 1)[0]


def greedy_line(model, tokenizer, prompt: str, max_new_tokens: int = 48) -> str:
    """Greedily continue `prompt` and return the text up to the first newline."""
    return first_line(greedy_continuation(model, tokenizer, prompt, max_new_tokens))


def exact_match(generated: str, reference: str) -> bool:
    """Lines match if they are equal after stripping surrounding whitespace."""
    return generated.strip() == reference.strip()
