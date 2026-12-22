"""Score and generate from one pass over the context (KV cache reuse).

AI-written (Claude Code, 22 Dec 2026), disclosed in the AI-use log. Asked for in
Dr Diptesh Kanojia's synopsis feedback (point 5).

Scoring a completion and generating from its context both start by reading the
same context, which is nearly all of the prompt. SharedContext reads it once,
keeps the attention cache, and uses it for both:

- score(context, completion) runs the context, then the completion on top of
  it, and cuts the cache back to the context;
- generate(prompt) continues greedily from that cache when `prompt` is the
  context just scored, and reads the prompt afresh otherwise.

The context's tokens must be exactly the first tokens of context + completion.
That fails when a token straddles the boundary; score then falls back to
rca.surprisal.score_completion, and `fallbacks` counts how often.

The numbers are not guaranteed to equal the single-pass path bit for bit:
bfloat16 attention over a different split of the same tokens rounds
differently. run_mvp.py --check-cache measures the difference on real rows.

Only for models without sliding-window layers (Qwen2.5 as configured here),
because a sliding cache drops old tokens and cannot be cut back safely.
"""

import torch

from rca.generation import first_newline_reached
from rca.surprisal import TokenScore, encode_completion, score_completion, token_scores


def supports_shared_context(model) -> bool:
    cfg = model.config
    return cfg.model_type == "qwen2" and not cfg.use_sliding_window


def eos_ids(model) -> set[int]:
    eos = model.generation_config.eos_token_id
    if eos is None:
        return set()
    return set(eos) if isinstance(eos, (list, tuple)) else {eos}


class SharedContext:
    """`score` and `generate` for rca.mvp.run_row, sharing one context cache."""

    def __init__(self, model, tokenizer, max_new_tokens: int, stop_at_newline: bool = True):
        if not supports_shared_context(model):
            raise ValueError(f"cache reuse is not supported for {model.config.model_type}")
        self.model, self.tokenizer = model, tokenizer
        self.max_new_tokens, self.stop_at_newline = max_new_tokens, stop_at_newline
        self.fallbacks = 0
        self._context = None  # the text whose cache is held
        self._cache = None
        self._next_logits = None  # prediction for the first token after the context

    def _forward(self, ids: torch.Tensor, cache, keep: int):
        with torch.no_grad():
            return self.model(input_ids=ids.to(self.model.device), past_key_values=cache,
                              use_cache=True, logits_to_keep=keep)

    def _read(self, context: str, ids: torch.Tensor) -> None:
        self._context = None  # stays None if the forward pass fails
        out = self._forward(ids, None, 1)
        self._cache, self._next_logits = out.past_key_values, out.logits[0, -1:]
        self._context = context

    def score(self, context: str, completion: str) -> list[TokenScore]:
        enc = encode_completion(self.tokenizer, context, completion)
        first = enc.positions[0]
        context_ids = self.tokenizer(context, return_tensors="pt")["input_ids"]
        if not torch.equal(context_ids[0], enc.input_ids[0, :first]):
            self.fallbacks += 1
            self._context = None
            return score_completion(self.model, self.tokenizer, context, completion)
        self._read(context, context_ids)
        rows = self._next_logits
        rest = enc.input_ids[:, first:-1]  # the last token predicts nothing we need
        if rest.shape[1]:
            out = self._forward(rest, self._cache, rest.shape[1])
            rows = torch.cat([rows, out.logits[0]])
            self._cache.crop(-rest.shape[1])
        assert self._cache.get_seq_length() == first
        return token_scores(enc, rows)

    def generate(self, prompt: str) -> str:
        """Greedy text after `prompt`. Uses up the held cache."""
        if self._context != prompt:
            self._read(prompt, self.tokenizer(prompt, return_tensors="pt")["input_ids"])
        cache, logits, stop = self._cache, self._next_logits, eos_ids(self.model)
        self._context = self._cache = self._next_logits = None
        new: list[int] = []
        while True:
            token = int(logits[-1].argmax())
            new.append(token)
            if token in stop or len(new) >= self.max_new_tokens:
                break
            if self.stop_at_newline and first_newline_reached(self.tokenizer, new):
                break
            logits = self._forward(torch.tensor([[token]]), cache, 1).logits[0]
        return self.tokenizer.decode(new, skip_special_tokens=True)
