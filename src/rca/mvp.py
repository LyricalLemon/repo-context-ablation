"""MVP run: surprisal and greedy generation for each prompt row, and a summary.

AI-written (Claude Code, 9 Dec 2026; check_shared_counts added 21 Dec 2026;
optional benchmark cursor added 22 Dec 2026), disclosed in the AI-use log.
scripts/run_mvp.py loads the model and calls these; they take the model only
through the `score` and `generate` functions passed in, so they run on CPU in
the tests.

Each prompt row (scripts/build_prompts.py) holds `context`, which ends just
before the prompt's final dot, and `completion`, which is "." + ground truth
+ newline (the backed-up cursor, decided 22 Nov 2026). For each row:

- surprisal of every completion token given the context;
- the target's bits over the span "dot + name" (for example ".concatenate",
  decided 9 Dec 2026). It is a whole number of tokens under both tokenisers
  as far as checked, because Qwen merges the dot into the name. The name-only
  sum is kept too, with its `exact` flag;
- `em`: the first line of greedy text from the backed-up cursor, against the
  completion's line (the model must also write the dot);
- `em_standard`: the first line of greedy text from the benchmark's own
  cursor (context + "."), against the ground truth, for comparison with
  published CrossCodeEval figures. Both raw greedy texts are saved, so
  CrossCodeEval's own post-processing can be applied later without the GPU.
  Off by default since 22 Dec 2026 (the fields are then None): it doubles the
  generation, and the pilot has settled the choice of cursor. Raw text ends at
  the first newline unless the run asks for full generation.
"""

import json
import statistics
import time
from pathlib import Path
from typing import Callable

from rca.conditions import ALL_CONDITIONS
from rca.generation import exact_match, first_line
from rca.packer import count_tokens
from rca.surprisal import TokenScore, span_bits
from rca.symbols import task_target

# Fields copied from the prompt row into each result row.
COPY_FIELDS = (
    "task_id", "repo_id", "file", "condition",
    "context_tokens", "prefix_tokens", "retrieved_tokens",
    "relevant_packed", "first_relevant_rank", "n_spans",
)

MAIN_FIELDS = ("graph_tokens", "graph_holds_definition", "bm25_holds_definition", "graph_parsed",
               "usage_ranked_by_bm25")

Score = Callable[[str, str], list[TokenScore]]
Generate = Callable[[str], str]


def check_shared_counts(rows: list[dict], tokenizer) -> None:
    """Raise unless `tokenizer` counts every row's whole context (retrieved block and
    prefix together) exactly as the prompt file recorded it.

    Used when a model runs on a prompt file built for another model with identical
    tokeniser files (Qwen2.5-7B base on Qwen2.5-Coder's prompts): the budgets then
    hold for it too. A second check, by counting rather than by file hashes.
    """
    for r in rows:
        n = count_tokens(tokenizer, r["context"])
        if n != r["context_tokens"]:
            raise ValueError(f"{r['task_id']} {r['condition']}: this tokeniser counts {n} context tokens, "
                             f"the prompt file {r['context_tokens']}")


def split_completion(completion: str) -> str:
    """The ground truth inside a backed-up completion ("." + ground truth + newline)."""
    if not (completion.startswith(".") and completion.endswith("\n")):
        raise ValueError(f"not a backed-up completion: {completion!r}")
    return completion[1:-1]


def target_spans(completion: str) -> dict:
    """The target name and its character spans within the completion.

    dot_name covers "." + name, from character 0; name_only covers the name alone.
    """
    groundtruth = split_completion(completion)
    name = task_target(groundtruth)
    if name is None:
        raise ValueError(f"ground truth does not start with an identifier: {groundtruth!r}")
    return {"name": name, "dot_name": (0, 1 + len(name)), "name_only": (1, 1 + len(name))}


def run_row(row: dict, *, score: Score, generate: Generate,
            standard_cursor: bool = True) -> tuple[dict, list[dict]]:
    """Score and generate for one prompt row. Returns (result row, token rows).

    Without standard_cursor, nothing is generated from the benchmark's own
    cursor and the *_standard fields are None."""
    context, completion = row["context"], row["completion"]
    groundtruth = split_completion(completion)
    spans = target_spans(completion)
    name = spans["name"]

    t0 = time.perf_counter()
    scores = score(context, completion)
    t1 = time.perf_counter()
    raw = generate(context)
    raw_standard = generate(context + ".") if standard_cursor else None
    t2 = time.perf_counter()

    line = first_line(raw)
    line_standard = first_line(raw_standard) if standard_cursor else None
    result = {
        **{k: row[k] for k in COPY_FIELDS},
        # added to the prompts on 9 Dec 2026; None for prompt files built before
        "target_in_retrieved": row.get("target_in_retrieved"),
        # added to the prompts on 18 Dec 2026 (pilot); None for prompt files built before
        "prompt_format": row.get("prompt_format"),
        "oracle_tokens": row.get("oracle_tokens"),
        "filler_tokens": row.get("filler_tokens"),
        "tokens_by_model": row.get("tokens_by_model"),
        # bm25_graph and usage rows only (22 Dec 2026)
        **{k: row[k] for k in MAIN_FIELDS if k in row},
        "target": name,
        "line_tokens": len(scores),
        "line_bits": sum(t.bits for t in scores),
        "straddling_tokens": sum(t.straddles for t in scores),
        "target_bits": span_bits(scores, *spans["dot_name"], text="." + name).to_dict(),
        "name_bits": span_bits(scores, *spans["name_only"], text=name).to_dict(),
        "generated": line,
        "em": exact_match(line, completion.rstrip("\n")),
        "generated_standard": line_standard,
        "em_standard": exact_match(line_standard, groundtruth) if standard_cursor else None,
        "generated_raw": raw,
        "generated_standard_raw": raw_standard,
        "seconds_score": round(t1 - t0, 3),
        "seconds_generate": round(t2 - t1, 3),
    }
    tokens = [{"task_id": row["task_id"], "condition": row["condition"], **t.to_dict()} for t in scores]
    return result, tokens


# --- resuming ----------------------------------------------------------------

def _read_complete_lines(path: Path) -> list[str]:
    """Lines of a JSONL file, without a final line cut short by an interruption."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    complete, tail = lines[:-1], lines[-1]  # tail is "" when the file ends with a newline
    if tail:
        print(f"note: dropping an incomplete last line of {path.name}")
    return complete


def prune_for_resume(run: Path) -> set[tuple[str, str]]:
    """Make a run folder consistent for resuming, and return the finished pairs.

    A (task, condition) pair is finished when its row is in results.jsonl. The
    runner writes a pair's tokens before its result, so an interruption can
    leave tokens without a result; those tokens are removed here, so the
    rerun does not duplicate them. An incomplete last line is dropped.
    """
    results_path, tokens_path = run / "results.jsonl", run / "tokens.jsonl"
    results = _read_complete_lines(results_path)
    done = set()
    for line in results:
        r = json.loads(line)
        pair = (r["task_id"], r["condition"])
        if pair in done:
            raise ValueError(f"duplicate result for {pair} in {results_path}")
        done.add(pair)
    tokens = []
    for line in _read_complete_lines(tokens_path):
        t = json.loads(line)
        if (t["task_id"], t["condition"]) in done:
            tokens.append(line)
    results_path.write_text("".join(line + "\n" for line in results), encoding="utf-8")
    tokens_path.write_text("".join(line + "\n" for line in tokens), encoding="utf-8")
    return done


def check_resume(meta: dict, *, prompts_sha256: str, model: str, max_new_tokens: int, commit: str,
                 settings: dict | None = None) -> None:
    """Refuse to resume a run whose inputs or code differ from this one."""
    cfg = meta["config"]
    problems = []
    if cfg["prompts_sha256"] != prompts_sha256:
        problems.append("the prompts file has changed")
    if cfg["model"] != model:
        problems.append(f"the run used model {cfg['model']!r}, not {model!r}")
    if cfg["max_new_tokens"] != max_new_tokens:
        problems.append(f"the run used max_new_tokens {cfg['max_new_tokens']}, not {max_new_tokens}")
    if meta["git"]["commit"] != commit:
        problems.append(f"the run started at commit {meta['git']['commit'][:7]}, now at {commit[:7]}")
    for k, v in (settings or {}).items():
        if cfg.get(k) != v:
            problems.append(f"the run used {k} {cfg.get(k)!r}, not {v!r}")
    if problems:
        raise ValueError("cannot resume: " + "; ".join(problems))


# --- summary -----------------------------------------------------------------

def _mean(xs: list[float]) -> float | None:
    return round(statistics.mean(xs), 3) if xs else None


def _median(xs: list[float]) -> float | None:
    return round(statistics.median(xs), 3) if xs else None


def _group(rows: list[dict]) -> dict:
    target = [r["target_bits"]["bits"] for r in rows]
    return {
        "n": len(rows),
        "em": sum(r["em"] for r in rows),
        "em_standard": (None if any(r["em_standard"] is None for r in rows)
                        else sum(r["em_standard"] for r in rows)),
        "line_bits_mean": _mean([r["line_bits"] for r in rows]),
        "target_bits_mean": _mean(target),
        "target_bits_median": _median(target),
        "target_span_not_exact": sum(not r["target_bits"]["exact"] for r in rows),
    }


def summarise(results: list[dict]) -> dict:
    """Counts and means per condition, and paired drops against no context.

    Descriptive only: intervals and tests belong to the statistics module.
    """
    conditions = [c for c in ALL_CONDITIONS if any(r["condition"] == c for r in results)]
    by = {c: {r["task_id"]: r for r in results if r["condition"] == c} for c in conditions}
    out = {"conditions": {c: _group(list(by[c].values())) for c in conditions}}

    if "none" in by:
        paired = {}
        for c in conditions:
            if c == "none":
                continue
            tasks = sorted(by["none"].keys() & by[c].keys())
            drops = [by["none"][t]["target_bits"]["bits"] - by[c][t]["target_bits"]["bits"] for t in tasks]
            paired[c] = {
                "n": len(tasks),
                "target_bits_drop_mean": _mean(drops),
                "target_bits_drop_median": _median(drops),
                "tasks_lower": sum(d > 0 for d in drops),
                "em_gained": sum(by[c][t]["em"] and not by["none"][t]["em"] for t in tasks),
                "em_lost": sum(by["none"][t]["em"] and not by[c][t]["em"] for t in tasks),
            }
        out["paired_vs_none"] = paired

    if "oracle_first" in by and "oracle_last" in by:  # pilot control, report-only (added 18 Dec 2026)
        first, last = by["oracle_first"], by["oracle_last"]
        tasks = sorted(first.keys() & last.keys())
        diffs = [first[t]["target_bits"]["bits"] - last[t]["target_bits"]["bits"] for t in tasks]
        out["oracle_position"] = {
            "n": len(tasks),
            "first_target_bits_mean": _mean([first[t]["target_bits"]["bits"] for t in tasks]),
            "last_target_bits_mean": _mean([last[t]["target_bits"]["bits"] for t in tasks]),
            "first_minus_last_mean": _mean(diffs),
            "first_minus_last_median": _median(diffs),
            "tasks_first_higher": sum(d > 0 for d in diffs),
            "em_first": sum(first[t]["em"] for t in tasks),
            "em_last": sum(last[t]["em"] for t in tasks),
            "em_first_only": sum(first[t]["em"] and not last[t]["em"] for t in tasks),
            "em_last_only": sum(last[t]["em"] and not first[t]["em"] for t in tasks),
        }

    if "bm25" in by:
        rows = list(by["bm25"].values())
        out["bm25_by_relevant_packed"] = {
            "packed": _group([r for r in rows if r["relevant_packed"]]),
            "not_packed": _group([r for r in rows if not r["relevant_packed"]]),
        }
        if all(r.get("target_in_retrieved") is not None for r in rows):
            out["bm25_by_target_in_retrieved"] = {
                "name_shown": _group([r for r in rows if r["target_in_retrieved"]]),
                "name_not_shown": _group([r for r in rows if not r["target_in_retrieved"]]),
            }
    return out
