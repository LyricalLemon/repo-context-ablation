"""Prompt packer: fit retrieved code and the current-file prefix to token budgets.

AI-written (Claude Code, 4 Dec 2026), disclosed in the AI-use log.

Rules (MVP plan approved 4 Dec 2026):

- Greedy best-first packing. Chunks are taken in rank order; a chunk is added
  if the rendered retrieved block still fits the budget, otherwise it is
  skipped and the next one is tried. Packing stops when the ranking runs out
  or fewer than MIN_REMAINING tokens are left. Chunks are never cut.
- Overlapping or touching chunks from the same file are merged into one span,
  so no line is shown twice and a chunk costs only its new lines.
- Spans are placed in reverse rank order: the best-ranked span sits last,
  nearest the cursor. A merged span takes its best chunk's rank.
- Token counts are exact: the block is rendered as the prompt holds it
  (rca.prompt.render_snippets, "# file:" headers included) and counted with
  the model's tokeniser, without special tokens.
- The current-file prefix is cut from the start, in whole lines; a snippet
  (the oracle) is cut from the end, in whole lines, so a class header survives.
  Both searches assume that removing lines never adds tokens, and the result
  is checked against the budget afterwards.
"""

from dataclasses import dataclass

from rca.chunking import Chunk, split_lines
from rca.prompt import render_snippets

MIN_REMAINING = 32


def count_tokens(tokenizer, text: str) -> int:
    if not text:
        return 0
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _largest_true(lo: int, hi: int, ok) -> int:
    """Largest k in [lo, hi] with ok(k), given ok(lo) is true and ok is
    true up to some point and false after it."""
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def cut_prefix(tokenizer, text: str, budget: int) -> tuple[str, int, bool]:
    """Drop whole lines from the start of `text` until it fits `budget` tokens.

    Returns (text, lines dropped, mid_line). If even the last line alone is
    over budget, characters are dropped from its start too, and mid_line is True.
    """
    if count_tokens(tokenizer, text) <= budget:
        return text, 0, False
    lines = split_lines(text)
    n = len(lines)
    # keep(k): the last k lines fit. keep(0) is true (empty text).
    k = _largest_true(0, n, lambda k: count_tokens(tokenizer, "".join(lines[n - k:])) <= budget)
    if k > 0:
        out = "".join(lines[n - k:])
        assert count_tokens(tokenizer, out) <= budget
        return out, n - k, False
    last = lines[-1]
    m = _largest_true(0, len(last), lambda m: count_tokens(tokenizer, last[len(last) - m:]) <= budget)
    out = last[len(last) - m:]
    assert count_tokens(tokenizer, out) <= budget
    return out, n - 1, True


def cut_snippet_end(tokenizer, path: str, text: str, budget: int) -> tuple[str, int]:
    """Drop whole lines from the end of a snippet until its rendered block fits.

    Returns (text, lines dropped). Text that fits is returned unchanged; if not
    even the first line fits, the text is empty.
    """
    lines = split_lines(text)
    fits = lambda k: count_tokens(tokenizer, render_snippets([(path, "".join(lines[:k]))])) <= budget
    if fits(len(lines)):
        return text, 0
    if not fits(0):  # the header line alone is over budget
        return "", len(lines)
    k = _largest_true(0, len(lines), fits)
    return "".join(lines[:k]), len(lines) - k


@dataclass(frozen=True)
class Span:
    file: str
    start_line: int  # 0-based, inclusive
    end_line: int    # 0-based, exclusive
    text: str
    best_rank: int   # 1-based rank of the best chunk merged into it


def merge_spans(selected: list[tuple[Chunk, int]], files: dict[str, str]) -> list[Span]:
    """Merge (chunk, rank) pairs that overlap or touch within a file, and order
    the spans for the prompt: worst rank first, best rank last."""
    by_file: dict[str, list[tuple[Chunk, int]]] = {}
    for chunk, rank in selected:
        by_file.setdefault(chunk.file, []).append((chunk, rank))
    spans = []
    for path, items in by_file.items():
        lines = split_lines(files[path])
        items.sort(key=lambda cr: cr[0].start_line)
        start, end, best = items[0][0].start_line, items[0][0].end_line, items[0][1]
        for chunk, rank in items[1:]:
            if chunk.start_line <= end:  # overlaps or touches
                end = max(end, chunk.end_line)
                best = min(best, rank)
            else:
                spans.append(Span(path, start, end, "".join(lines[start:end]), best))
                start, end, best = chunk.start_line, chunk.end_line, rank
        spans.append(Span(path, start, end, "".join(lines[start:end]), best))
    spans.sort(key=lambda s: -s.best_rank)
    return spans


@dataclass(frozen=True)
class Packed:
    snippets: list[tuple[str, str]]  # (path, text), in prompt order
    spans: list[Span]
    chunk_ids: list[str]             # chunks used, in rank order
    tokens: int                      # tokens in the rendered retrieved block
    skipped: int                     # chunks tried and skipped for lack of room


def pack(tokenizer, ranked: list[Chunk], files: dict[str, str], budget: int,
         min_remaining: int = MIN_REMAINING) -> Packed:
    """Greedy best-first packing of `ranked` chunks into `budget` tokens."""
    selected: list[tuple[Chunk, int]] = []
    spans: list[Span] = []
    used = skipped = 0
    for rank, chunk in enumerate(ranked, 1):
        if budget - used < min_remaining:
            break
        trial = merge_spans(selected + [(chunk, rank)], files)
        n = count_tokens(tokenizer, render_snippets([(s.file, s.text) for s in trial]))
        if n <= budget:
            selected.append((chunk, rank))
            spans, used = trial, n
        else:
            skipped += 1
    return Packed(
        snippets=[(s.file, s.text) for s in spans],
        spans=spans,
        chunk_ids=[c.id for c, _ in selected],
        tokens=used,
        skipped=skipped,
    )
