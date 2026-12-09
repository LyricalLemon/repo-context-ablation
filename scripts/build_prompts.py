"""Build every MVP prompt: the sampled tasks x four conditions (none, random, bm25, oracle).

AI-written (Claude Code, 4 Dec 2026), disclosed in the AI-use log.
See rca.packer for the packing rules and rca.conditions for the conditions.

Usage (lab machine, inside the rca environment; CPU only, tokeniser only):
    python scripts/build_prompts.py                 # Qwen tokeniser, budgets 2048 / 2048
    python scripts/build_prompts.py --force         # overwrite existing prompts

Output in $FYP/data/cceval/ (refuses to overwrite without --force):
    mvp_prompts_<model>.jsonl       one row per task and condition, with context and completion
    mvp_prompts_<model>_meta.json   run metadata, settings, input hashes and a summary
    mvp_prompts_<model>_check.md    all four prompts of the first two tasks, for checking by eye
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

from rca.conditions import CONDITIONS, Config, build_task_prompts, mentions
from rca.data.cceval import load_tasks
from rca.models import get_spec, load_tokenizer
from rca.packer import count_tokens
from rca.repo import read_py_files
from rca.runlog import run_metadata, write_json

FYP = Path(os.environ.get("FYP", "/vol/research/Noah_Dias_FYP"))
CHECK_TASKS = 2


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", default=str(FYP / "benchmarks" / "cceval"))
    ap.add_argument("--data", default=str(FYP / "data" / "cceval"))
    ap.add_argument("--sample", default="mvp_sample", help="sample name, without extension")
    ap.add_argument("--model", default="qwen", help="whose tokeniser counts the budgets")
    ap.add_argument("--budget", type=int, default=Config.budget)
    ap.add_argument("--prefix-budget", type=int, default=Config.prefix_budget)
    ap.add_argument("--query-lines", type=int, default=Config.query_lines)
    ap.add_argument("--seed", type=int, default=Config.seed)
    ap.add_argument("--force", action="store_true", help="overwrite existing prompts")
    args = ap.parse_args()

    data = Path(args.data)
    out_name = f"mvp_prompts_{args.model}"
    out_path = data / f"{out_name}.jsonl"
    if out_path.exists() and not args.force:
        print(f"{out_path} exists; pass --force to overwrite it", file=sys.stderr)
        return 1

    sample_path = data / f"{args.sample}.jsonl"
    sample_meta = json.loads((data / f"{args.sample}_meta.json").read_text())
    defs_hash = sha256(data / "definitions.jsonl")
    if sample_meta["config"]["definitions_sha256"] != defs_hash:
        print("definitions.jsonl has changed since the sample was drawn; redraw the sample first",
              file=sys.stderr)
        return 1

    sample = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines()]
    wanted = {r["task_id"] for r in sample}
    tasks = {t.task_id: t for t in load_tasks(Path(args.benchmark) / "python" / "line_completion.jsonl")
             if t.task_id in wanted}
    cfg = Config(budget=args.budget, prefix_budget=args.prefix_budget,
                 query_lines=args.query_lines, seed=args.seed)
    tok = load_tokenizer(args.model)

    rows = []
    for i, srow in enumerate(sample, 1):
        task = tasks[srow["task_id"]]
        files = read_py_files(data / "repos" / task.repo_id).files
        task_rows = build_task_prompts(task, srow, files, tok, cfg)
        for r in task_rows:  # independent recount from the saved text
            block = r["context"][:r["retrieved_chars"]]
            prefix = r["context"][len(r["context"]) - r["prefix_chars"]:]
            assert count_tokens(tok, block) == r["retrieved_tokens"] <= cfg.budget, r["task_id"]
            assert count_tokens(tok, prefix) == r["prefix_tokens"] <= cfg.prefix_budget, r["task_id"]
            assert r["context"].endswith(f"# file: {task.file}\n" + prefix), r["task_id"]
            assert (r["context"] + r["completion"]).endswith("." + task.groundtruth + "\n"), r["task_id"]
            if r["condition"] == "random":  # decided 9 Dec 2026: random never shows the target name
                assert not mentions(srow["target"], block), r["task_id"]
        rows += task_rows
        print(f"  {i:2d}/{len(sample)} {task.task_id}: " + ", ".join(
            f"{r['condition']} {r['retrieved_tokens']}" for r in task_rows))

    with open(out_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    summary = summarise(rows, cfg)
    config = {
        "script": "build_prompts.py", **vars(args), "settings": cfg.to_dict(),
        "sample_sha256": sha256(sample_path), "definitions_sha256": defs_hash,
    }
    write_json(data / f"{out_name}_meta.json",
               {**run_metadata(config, model_spec=get_spec(args.model), seed=args.seed), "summary": summary})
    (data / f"{out_name}_check.md").write_text(check_report(rows, sample[:CHECK_TASKS]), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


def summarise(rows: list[dict], cfg: Config) -> dict:
    by = {c: [r for r in rows if r["condition"] == c] for c in CONDITIONS}
    bm25 = by["bm25"]
    ranks = [r["first_relevant_rank"] for r in bm25]
    n = len(bm25)
    return {
        "rows": len(rows),
        "tasks": n,
        "retrieved_tokens": {c: {"mean": round(statistics.mean(r["retrieved_tokens"] for r in rs), 1),
                                 "min": min(r["retrieved_tokens"] for r in rs),
                                 "max": max(r["retrieved_tokens"] for r in rs)} for c, rs in by.items()},
        "context_tokens_max": max(r["context_tokens"] for r in rows),
        "target_in_retrieved": {c: sum(r["target_in_retrieved"] for r in rs) for c, rs in by.items()},
        "prefixes_cut": sum(r["prefix_lines_dropped"] > 0 or r["prefix_mid_line"] for r in by["none"]),
        "prefixes_cut_mid_line": sum(r["prefix_mid_line"] for r in by["none"]),
        "oracles_cut": sum(r["oracle_lines_dropped"] > 0 for r in by["oracle"]),
        "bm25": {
            # a task counts as found at k if any relevant chunk is in the top k
            "hit_at_k": {k: sum(x is not None and x <= k for x in ranks) / n for k in (1, 5, 10)},
            "mrr": round(sum(1 / x for x in ranks if x) / n, 4),
            "never_ranked": sum(x is None for x in ranks),
            "relevant_packed": sum(r["relevant_packed"] for r in bm25),
            "chunks_packed_mean": round(statistics.mean(len(r["chunks"]) for r in bm25), 1),
            "spans_mean": round(statistics.mean(r["n_spans"] for r in bm25), 1),
        },
        "random": {
            "relevant_packed": sum(r["relevant_packed"] for r in by["random"]),
            "chunks_packed_mean": round(statistics.mean(len(r["chunks"]) for r in by["random"]), 1),
            "spans_mean": round(statistics.mean(r["n_spans"] for r in by["random"]), 1),
        },
        "budget": cfg.budget,
        "prefix_budget": cfg.prefix_budget,
    }


def check_report(rows: list[dict], sample: list[dict]) -> str:
    out = ["# MVP prompts: check by eye\n",
           "All four conditions for the first tasks of the sample. The completion follows `⟨COMPLETION⟩`.\n"]
    for srow in sample:
        out.append(f"## {srow['task_id']} ({srow['repo_id']})\n")
        out.append(f"Target `{srow['target']}` ({srow['kind']}), defined in `{srow['primary']['file']}` "
                   f"line {srow['primary']['line'] + 1}.\n")
        for r in rows:
            if r["task_id"] != srow["task_id"]:
                continue
            out.append(f"### {r['condition']}\n")
            out.append(f"- retrieved {r['retrieved_tokens']} tokens, prefix {r['prefix_tokens']}, "
                       f"context {r['context_tokens']}; chunks {len(r['chunks'])} in {r['n_spans']} span(s); "
                       f"relevant packed: {r['relevant_packed']}; first relevant rank: {r['first_relevant_rank']}\n")
            out.append("```python\n" + r["context"] + "⟨COMPLETION⟩" + r["completion"] + "```\n")
    return "\n".join(out)


if __name__ == "__main__":
    sys.exit(main())
