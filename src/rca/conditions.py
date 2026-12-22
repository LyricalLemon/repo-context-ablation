"""Build the prompt for each MVP condition: none, random, bm25, oracle.

AI-written (Claude Code, 4 Dec 2026), disclosed in the AI-use log.

All four conditions share the current-file prefix (the backed-up context, cut
to its budget) and the completion ("." + ground truth + newline). They differ
only in the retrieved block before it:

- none:   nothing.
- random: chunks in a random order, packed to the budget. Chunks that hold the
          definition are left out (decided 4 Dec 2026), and so are chunks
          whose text or path mentions the target name as a whole word
          (decided 9 Dec 2026, after the MVP run found the name, from usage
          sites, in 13 of 50 random blocks). Random therefore means "the same
          amount of code from the same repository, without the name".
- bm25:   chunks ranked by BM25, packed to the budget. The query is the last
          `query_lines` lines of the prefix.
- oracle: the definition unit (rca.symbols.oracle_snippet), cut from the end
          if it is over budget.

The current file is never indexed (decision of 22 Nov 2026).

Every row records `target_in_retrieved`: whether its retrieved block mentions
the target name as a whole word (added 9 Dec 2026, also AI-written).

Pilot additions (18 Dec 2026, also AI-written; decisions by Noah Dias):

- oracle_first / oracle_last: the definition plus random filler, with the
  definition at the start of the block (farthest from the cursor) or at the
  end (next to the current file). The filler follows the random rules and the
  same shuffle, and is packed so that the whole block fits the budget in
  either position; it is identical in both. Only position changes.
- Native rows: with `repo_name`, the conditions in `native_conditions` are
  also rendered in Qwen's native format (rca.prompt.native_prompt) from the
  same snippets as their plain rows, so only the format changes. The
  "<|repo_name|>" line is a fixed header (`header_tokens`), not retrieved code.
- Rows also record `prompt_format`, `block_offset` (where the retrieved block
  starts in the context), `header_tokens`, `oracle_tokens` and `filler_tokens`.

Main-study additions (22 Dec 2026, also AI-written; plan approved by Noah Dias):

- bm25_graph: definitions reached from the names near the cursor (rca.graph)
  take up to `graph_budget` of the budget and sit nearest the cursor; BM25
  chunks, ranked by the same query as bm25, fill the rest. Lines the graph
  shows are not repeated. The total budget is that of bm25 (H1). The graph
  gets the text before the cursor and the other files, never the target.
- usage: the name-only control from Dr Diptesh Kanojia's feedback. One chunk
  that mentions the target name and shows no line of its definition: the first
  such chunk in the BM25 ranking, or in file order if BM25 ranks none. It
  picks the chunk by the target name, so it is a control like the oracle, not a
  retriever. A task whose repository has no such chunk gets no usage row.

Rows of these two conditions carry extra fields; the other rows are unchanged.
"""

import random
import re
from dataclasses import asdict, dataclass

from rca.bm25 import BM25Index, code_tokens
from rca.chunking import fixed_windows, split_lines
from rca.graph import RepoGraph, expand, holds_definition, pack_beside, pack_graph
from rca.packer import count_tokens, cut_prefix, cut_snippet_end, pack
from rca.prompt import (
    backed_up_cursor,
    native_header,
    native_prompt,
    plain_prompt,
    render_snippets,
    render_snippets_native,
)
from rca.symbols import DefSite, is_relevant, oracle_snippet, task_target

CONDITIONS = ("none", "random", "bm25", "oracle")
PILOT_CONDITIONS = ("oracle_first", "oracle_last")
MAIN_CONDITIONS = ("bm25_graph", "usage")
ALL_CONDITIONS = CONDITIONS + PILOT_CONDITIONS + MAIN_CONDITIONS
ORACLE_CONDITIONS = ("oracle",) + PILOT_CONDITIONS


@dataclass(frozen=True)
class Config:
    budget: int = 2048         # tokens of retrieved code
    prefix_budget: int = 2048  # tokens of current-file prefix
    query_lines: int = 20
    window: int = 20
    stride: int = 10
    seed: int = 0
    graph_budget: int = 1024   # most tokens the graph may take of the budget (bm25_graph)
    outline_over: int = 512    # definitions longer than this are outlined (bm25_graph)

    def to_dict(self) -> dict:
        return asdict(self)


def mentions(name: str, text: str) -> bool:
    """True if `text` contains `name` as a whole identifier: not as part of a
    longer one, so "helper" is found in "util.helper(x)" but not in "helpers"."""
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text) is not None


def pick_usage(ranked, chunks, files: dict[str, str], target: str, sites: list[DefSite], tokenizer, budget: int):
    """The usage condition's chunk (see module docstring), or None."""
    ranked_ids = {c.id for c in ranked}
    for c in [*ranked, *(c for c in chunks if c.id not in ranked_ids)]:
        if not mentions(target, c.text):
            continue
        if any(c.file == s.file and c.start_line < s.end_line and c.end_line > s.start_line for s in sites):
            continue  # shows part of the definition
        if count_tokens(tokenizer, render_snippets([(c.file, c.text)])) <= budget:
            return c
    return None


def pack_filler(tokenizer, shuffled, files: dict[str, str], oracle: tuple[str, str], budget: int):
    """Random filler for the oracle-position conditions: packed so that the
    block with the definition at either end fits `budget`. Returns the Packed
    filler; its snippets are the same whichever end the definition takes."""
    room = budget - count_tokens(tokenizer, render_snippets([oracle])) - 1  # 1 for the join
    while True:
        filler = pack(tokenizer, shuffled, files, room)
        worst = max(count_tokens(tokenizer, render_snippets(order))
                    for order in ([oracle] + filler.snippets, filler.snippets + [oracle]))
        if worst <= budget:
            return filler
        room -= worst - budget  # tokenisation across a join added tokens; shrink and repack


def build_task_prompts(task, row: dict, files: dict[str, str], tokenizer, cfg: Config,
                       conditions: tuple[str, ...] = CONDITIONS, repo_name: str | None = None,
                       native_conditions: tuple[str, ...] = ()) -> list[dict]:
    """One row per condition for `task` (an rca.data.cceval.Task), whose
    definition sites are in `row` (a definitions / sample row) and whose
    repository files are `files`: plain rows for `conditions`, then native
    rows for `native_conditions` (which needs `repo_name`)."""
    unknown = set(conditions) - set(ALL_CONDITIONS)
    if unknown:
        raise ValueError(f"unknown conditions: {sorted(unknown)}")
    if native_conditions and repo_name is None:
        raise ValueError("native rows need repo_name")
    if set(native_conditions) - set(conditions):
        raise ValueError("native conditions must also be built in the plain format (they share snippets)")

    context, completion = backed_up_cursor(task.prompt, task.groundtruth)
    prefix, prefix_dropped, mid_line = cut_prefix(tokenizer, context, cfg.prefix_budget)

    chunks = fixed_windows({p: s for p, s in files.items() if p != task.file}, cfg.window, cfg.stride)
    sites = [DefSite.from_dict(s) for s in row["sites"]]
    relevant_ids = {c.id for c in chunks if is_relevant(c, sites)}

    window = "".join(split_lines(prefix)[-cfg.query_lines:])  # what BM25 and the graph both start from
    query = code_tokens(window)
    ranking = BM25Index([code_tokens(c.text) for c in chunks]).top_k(query)
    bm25_ranked = [chunks[i] for i, _ in ranking]
    rel_ranks = [r for r, c in enumerate(bm25_ranked, 1) if c.id in relevant_ids]

    target = task_target(task.groundtruth)
    if target is None:
        raise ValueError(f"{task.task_id}: ground truth does not start with an identifier")
    shuffled = [c for c in chunks if c.id not in relevant_ids
                and not mentions(target, c.text) and not mentions(target, c.file)]
    random.Random(f"{cfg.seed}:{task.task_id}").shuffle(shuffled)

    oracle_path, oracle_text = oracle_snippet(DefSite.from_dict(row["primary"]), files)
    oracle_text, oracle_dropped = cut_snippet_end(tokenizer, oracle_path, oracle_text, cfg.budget)
    oracle = (oracle_path, oracle_text)

    # cond -> (snippets in prompt order, chunk ids, spans, chunks skipped, filler tokens)
    picked = {"none": ([], [], 0, 0, None), "oracle": ([oracle], [], 1, 0, None)}
    for cond, ranked in (("random", shuffled), ("bm25", bm25_ranked)):
        p = pack(tokenizer, ranked, files, cfg.budget)
        picked[cond] = (p.snippets, p.chunk_ids, len(p.spans), p.skipped, None)
    if any(c in PILOT_CONDITIONS for c in conditions):
        f = pack_filler(tokenizer, shuffled, files, oracle, cfg.budget)
        filler_tokens = count_tokens(tokenizer, render_snippets(f.snippets))
        picked["oracle_first"] = ([oracle] + f.snippets, f.chunk_ids, len(f.spans) + 1, f.skipped, filler_tokens)
        picked["oracle_last"] = (f.snippets + [oracle], f.chunk_ids, len(f.spans) + 1, f.skipped, filler_tokens)
    extra: dict[str, dict] = {}  # fields only the main-study conditions carry
    if "usage" in conditions:
        c = pick_usage(bm25_ranked, chunks, files, target, sites, tokenizer, cfg.budget)
        if c is not None:
            picked["usage"] = ([(c.file, c.text)], [c.id], 1, 0, None)
            extra["usage"] = {"usage_ranked_by_bm25": any(r.id == c.id for r in bm25_ranked)}
    if "bm25_graph" in conditions:
        graph = RepoGraph({p: s for p, s in files.items() if p != task.file})
        found = expand(graph, task.file, context, window, tokenizer, cfg.outline_over)
        g = pack_graph(tokenizer, found.units, graph, cfg.graph_budget)
        p = pack_beside(tokenizer, bm25_ranked, files, g, cfg.budget)
        picked["bm25_graph"] = (p.snippets + g.snippets, p.chunk_ids, len(p.spans) + len(g.snippets), p.skipped, None)
        extra["bm25_graph"] = {
            "graph_tokens": g.tokens,
            "graph_units": [u.to_dict() for u in g.units],
            "graph_units_found": len(found.units),
            "graph_parsed": found.parsed,
            "graph_holds_definition": any(holds_definition(u, sites) for u in g.units),
            "bm25_holds_definition": any(b.file == s.file and b.start_line <= s.line < b.end_line
                                         for b in p.spans for s in sites),
        }
    conditions = tuple(c for c in conditions if c in picked)
    native_conditions = tuple(c for c in native_conditions if c in picked)

    oracle_tokens = count_tokens(tokenizer, render_snippets([oracle]))
    prefix_tokens = count_tokens(tokenizer, prefix)

    rows = []
    for fmt, conds in (("plain", conditions), ("native", native_conditions)):
        for cond in conds:
            snippets, chunk_ids, n_spans, skipped, filler_tokens = picked[cond]
            if fmt == "plain":
                header = ""
                block = render_snippets(snippets) if snippets else ""
                prompt = plain_prompt(snippets, task.file, prefix)
            else:
                header = native_header(repo_name)
                block = render_snippets_native(snippets)
                prompt = native_prompt(snippets, repo_name, task.file, prefix)
            retrieved_tokens = count_tokens(tokenizer, block)
            if retrieved_tokens > cfg.budget:
                raise ValueError(f"{task.task_id} {cond} ({fmt}): {retrieved_tokens} retrieved tokens "
                                 f"over the budget of {cfg.budget}")
            is_oracle = cond in ORACLE_CONDITIONS
            more = extra.get(cond, {})
            rows.append({
                "task_id": task.task_id,
                "repo_id": task.repo_id,
                "file": task.file,
                "condition": cond,
                "context": prompt,
                "completion": completion,
                "retrieved_tokens": retrieved_tokens,
                "retrieved_chars": len(block),
                "prefix_tokens": prefix_tokens,
                "prefix_chars": len(prefix),
                "context_tokens": count_tokens(tokenizer, prompt),
                "prefix_lines_dropped": prefix_dropped,
                "prefix_mid_line": mid_line,
                "chunks": chunk_ids,
                "n_spans": n_spans,
                "n_skipped": skipped,
                "relevant_packed": (is_oracle or any(c in relevant_ids for c in chunk_ids)
                                    or any(more.get(k, False) for k in
                                           ("graph_holds_definition", "bm25_holds_definition"))),
                "first_relevant_rank": (min(rel_ranks) if rel_ranks else None) if cond == "bm25" else None,
                "target_in_retrieved": mentions(target, block),
                "n_relevant": len(relevant_ids),
                "n_chunks": len(chunks),
                "oracle_lines_dropped": oracle_dropped if is_oracle else None,
                "prompt_format": fmt,
                "block_offset": len(header),
                "header_tokens": count_tokens(tokenizer, header) if header else 0,
                "oracle_tokens": oracle_tokens if is_oracle else None,
                "filler_tokens": filler_tokens,
                **more,
            })
    return rows
