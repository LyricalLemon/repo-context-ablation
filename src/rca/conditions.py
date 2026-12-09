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
"""

import random
import re
from dataclasses import asdict, dataclass

from rca.bm25 import BM25Index, code_tokens
from rca.chunking import fixed_windows, split_lines
from rca.packer import count_tokens, cut_prefix, cut_snippet_end, pack
from rca.prompt import backed_up_cursor, plain_prompt, render_snippets
from rca.symbols import DefSite, is_relevant, oracle_snippet, task_target

CONDITIONS = ("none", "random", "bm25", "oracle")


@dataclass(frozen=True)
class Config:
    budget: int = 2048         # tokens of retrieved code
    prefix_budget: int = 2048  # tokens of current-file prefix
    query_lines: int = 20
    window: int = 20
    stride: int = 10
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def mentions(name: str, text: str) -> bool:
    """True if `text` contains `name` as a whole identifier: not as part of a
    longer one, so "helper" is found in "util.helper(x)" but not in "helpers"."""
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text) is not None


def build_task_prompts(task, row: dict, files: dict[str, str], tokenizer, cfg: Config) -> list[dict]:
    """One row per condition for `task` (an rca.data.cceval.Task), whose
    definition sites are in `row` (a definitions / sample row) and whose
    repository files are `files`."""
    context, completion = backed_up_cursor(task.prompt, task.groundtruth)
    prefix, prefix_dropped, mid_line = cut_prefix(tokenizer, context, cfg.prefix_budget)

    chunks = fixed_windows({p: s for p, s in files.items() if p != task.file}, cfg.window, cfg.stride)
    sites = [DefSite.from_dict(s) for s in row["sites"]]
    relevant_ids = {c.id for c in chunks if is_relevant(c, sites)}

    query = code_tokens("".join(split_lines(prefix)[-cfg.query_lines:]))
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

    packed = {
        "random": pack(tokenizer, shuffled, files, cfg.budget),
        "bm25": pack(tokenizer, bm25_ranked, files, cfg.budget),
    }
    prefix_tokens = count_tokens(tokenizer, prefix)
    rows = []
    for cond in CONDITIONS:
        if cond in packed:
            p = packed[cond]
            snippets, chunk_ids, n_spans, skipped = p.snippets, p.chunk_ids, len(p.spans), p.skipped
        elif cond == "oracle":
            snippets, chunk_ids, n_spans, skipped = [(oracle_path, oracle_text)], [], 1, 0
        else:
            snippets, chunk_ids, n_spans, skipped = [], [], 0, 0
        block = render_snippets(snippets) if snippets else ""
        prompt = plain_prompt(snippets, task.file, prefix)
        rows.append({
            "task_id": task.task_id,
            "repo_id": task.repo_id,
            "file": task.file,
            "condition": cond,
            "context": prompt,
            "completion": completion,
            "retrieved_tokens": count_tokens(tokenizer, block),
            "retrieved_chars": len(block),
            "prefix_tokens": prefix_tokens,
            "prefix_chars": len(prefix),
            "context_tokens": count_tokens(tokenizer, prompt),
            "prefix_lines_dropped": prefix_dropped,
            "prefix_mid_line": mid_line,
            "chunks": chunk_ids,
            "n_spans": n_spans,
            "n_skipped": skipped,
            "relevant_packed": (cond == "oracle") or any(c in relevant_ids for c in chunk_ids),
            "first_relevant_rank": (min(rel_ranks) if rel_ranks else None) if cond == "bm25" else None,
            "target_in_retrieved": mentions(target, block),
            "n_relevant": len(relevant_ids),
            "n_chunks": len(chunks),
            "oracle_lines_dropped": oracle_dropped if cond == "oracle" else None,
        })
    return rows
