"""Greedy generation of the next line, and exact match.

AI-written (Claude Code, 20 Nov 2026), disclosed in the AI-use log.
greedy_continuation and first_line added 9 Dec 2026, also AI-written, so
runs can save the raw greedy text (for CrossCodeEval-style post-processing
later) as well as its first line. stop_at_newline added 22 Dec 2026, also
AI-written: the pilot spent 93% of its GPU time generating text after the line.
"""

import torch


def first_newline_reached(tokenizer, new_ids: list[int]) -> bool:
    """True once the text of the generated tokens holds a newline, so its first
    line is complete. Decoded as text because a newline is often merged into a
    longer token, such as Qwen's ")\\n"."""
    return "\n" in tokenizer.decode(new_ids, skip_special_tokens=True)


def greedy_continuation(model, tokenizer, prompt: str, max_new_tokens: int = 48,
                        stop_at_newline: bool = False) -> str:
    """Greedily continue `prompt` for max_new_tokens and return the raw text.

    By default generation always runs for max_new_tokens. With stop_at_newline
    it ends with the token that completes the first line; greedy decoding never
    looks ahead, so the first line is the same either way.
    """
    enc = tokenizer(prompt, return_tensors="pt").to(model.device)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    prompt_len = enc["input_ids"].shape[1]
    extra = {}
    if stop_at_newline:
        from transformers import StoppingCriteriaList

        def newline(input_ids, scores, **kwargs):
            done = first_newline_reached(tokenizer, input_ids[0, prompt_len:].tolist())
            return torch.tensor([done], device=input_ids.device)

        extra["stopping_criteria"] = StoppingCriteriaList([newline])
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad,
            **extra,
        )
    return tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)


def first_line(text: str) -> str:
    """The text up to, not including, the first newline."""
    return text.split("\n", 1)[0]


def greedy_line(model, tokenizer, prompt: str, max_new_tokens: int = 48) -> str:
    """Greedily continue `prompt` and return the text up to the first newline."""
    return first_line(greedy_continuation(model, tokenizer, prompt, max_new_tokens))


def exact_match(generated: str, reference: str) -> bool:
    """Lines match if they are equal after stripping surrounding whitespace."""
    return generated.strip() == reference.strip()
