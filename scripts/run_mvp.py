"""Run one model on every prompt of a prompt file: surprisal, greedy generation and exact match.

AI-written (Claude Code, 9 Dec 2026; --experiment and shared prompt files added
18 Dec 2026 for the pilot; models with an identical tokeniser added 21 Dec 2026),
disclosed in the AI-use log.
See rca.mvp for what is measured on each row.

Usage (lab machine with a 20 GB GPU, otter133 to otter162, inside the rca environment):
    python scripts/run_mvp.py --model qwen --limit 2 --check-logits-to-keep 8   # smoke run, 8 rows
    python scripts/run_mvp.py --model qwen                                      # all 200 rows
    python scripts/run_mvp.py --model qwen --resume $FYP/runs/mvp/<run folder>  # after an interruption

    # Pilot: the plain file serves both models (its meta's for_models), the native file Qwen only
    python scripts/run_mvp.py --model gemma --experiment pilot --prompts $FYP/data/cceval/pilot_prompts_plain.jsonl

    # A model not in for_models may use the file only if its tokeniser files are identical
    # to the budget tokeniser's, and every row's context recounts to the same number of
    # tokens (Qwen2.5-7B base on the Qwen2.5-Coder prompts). meta.json records both checks.
    python scripts/run_mvp.py --model qwen_base --experiment pilot --prompts $FYP/data/cceval/pilot_prompts_plain.jsonl

Output: $FYP/runs/<experiment>/<time>_<host>_<model>/ with
    meta.json       config, model and revision, git commit, prompts file and its sha256
    results.jsonl   one row per task and condition (written as each finishes)
    tokens.jsonl    every completion token's surprisal
    summary.json    per-condition counts and means, paired drops against no context
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

from rca.generation import greedy_continuation
from rca.models import MODELS, get_spec, load_model, load_tokenizer, same_tokenizer, tokenizer_fingerprint
from rca.mvp import check_resume, check_shared_counts, prune_for_resume, run_row, summarise
from rca.runlog import JsonlWriter, git_state, run_dir, run_metadata, write_json
from rca.surprisal import score_completion

FYP = Path(os.environ.get("FYP", "/vol/research/Noah_Dias_FYP"))
SEED = 0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--experiment", default="mvp", help="run folder group under $FYP/runs/ (mvp, pilot)")
    ap.add_argument("--prompts", help="prompt file (default: $FYP/data/cceval/mvp_prompts_<model>.jsonl)")
    ap.add_argument("--limit", type=int, help="only the first N tasks (all their conditions)")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--check-logits-to-keep", type=int, default=0, metavar="K",
                    help="also score the first K rows with full logits and report the largest difference")
    ap.add_argument("--resume", metavar="RUN_DIR", help="continue an interrupted run in this folder")
    args = ap.parse_args()

    prompts = Path(args.prompts or FYP / "data" / "cceval" / f"mvp_prompts_{args.model}.jsonl")
    prompts_meta = json.loads(prompts.with_name(prompts.stem + "_meta.json").read_text())
    pconf = prompts_meta["config"]
    for_models = pconf.get("for_models", [pconf["model"]])  # MVP files: only the budget tokeniser's model
    shared_tokenizer = None  # set when the model runs on another model's file through an identical tokeniser
    if args.model not in for_models:
        if not same_tokenizer(args.model, pconf["model"]):
            print(f"{prompts.name} is for {for_models} (budget counted with the {pconf['model']} tokeniser), "
                  f"not {args.model}, whose tokeniser differs", file=sys.stderr)
            return 1
        shared_tokenizer = pconf["model"]
    prompt_format = pconf.get("prompt_format", "plain")
    prompts_sha = sha256(prompts)

    rows = [json.loads(line) for line in prompts.read_text(encoding="utf-8").splitlines()]
    if args.limit:
        keep = list(dict.fromkeys(r["task_id"] for r in rows))[:args.limit]
        rows = [r for r in rows if r["task_id"] in set(keep)]

    if shared_tokenizer:
        try:
            check_shared_counts(rows, load_tokenizer(args.model))
        except ValueError as e:
            print(e, file=sys.stderr)
            return 1
        print(f"{args.model}: tokeniser files identical to {shared_tokenizer}'s, "
              f"and all {len(rows)} contexts recount to the file's token counts")

    spec = get_spec(args.model)
    git = git_state()
    if git["dirty"]:
        print("warning: uncommitted changes in the repository; meta.json records dirty=true")

    if args.resume:
        out = Path(args.resume)
        meta = json.loads((out / "meta.json").read_text())
        try:
            check_resume(meta, prompts_sha256=prompts_sha, model=args.model,
                         max_new_tokens=args.max_new_tokens, commit=git["commit"])
        except ValueError as e:
            print(e, file=sys.stderr)
            return 1
        done = prune_for_resume(out)
        meta.setdefault("resumes", []).append({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                               "host": os.uname().nodename, "done": len(done)})
        write_json(out / "meta.json", meta)
        print(f"resuming {out}: {len(done)} rows already done")
    else:
        out = run_dir(args.experiment, args.model)
        config = {
            "script": "run_mvp.py", "model": args.model, "prompts": str(prompts),
            "prompts_sha256": prompts_sha, "prompts_git": prompts_meta["git"],
            "prompts_settings": prompts_meta["config"].get("settings"),
            "limit": args.limit, "max_new_tokens": args.max_new_tokens,
            "check_logits_to_keep": args.check_logits_to_keep,
            "experiment": args.experiment, "budget_tokenizer": pconf["model"],
            "decoding": "greedy", "target_span": "dot_name", "prompt_format": prompt_format,
            "shared_tokenizer": shared_tokenizer,
            "tokenizer_fingerprint": tokenizer_fingerprint(args.model),
        }
        write_json(out / "meta.json", run_metadata(config, spec, seed=SEED))
        done = set()

    todo = [r for r in rows if (r["task_id"], r["condition"]) not in done]
    print(f"{len(todo)} of {len(rows)} rows to run -> {out}")
    if not todo:
        return finish(out, load_seconds=None, max_diff=None)

    torch.manual_seed(SEED)
    tok = load_tokenizer(args.model)
    t0 = time.time()
    model = load_model(args.model)
    load_seconds = round(time.time() - t0, 1)
    print(f"{spec.name} loaded in {load_seconds:.0f} s")

    def score(context: str, completion: str):
        return score_completion(model, tok, context, completion)

    def generate(prompt: str) -> str:
        return greedy_continuation(model, tok, prompt, args.max_new_tokens)

    max_diff = None
    checks_left = args.check_logits_to_keep
    with JsonlWriter(out / "tokens.jsonl") as tokens_out, JsonlWriter(out / "results.jsonl") as results_out:
        for i, row in enumerate(todo, 1):
            result, tokens = run_row(row, score=score, generate=generate)
            if checks_left > 0:
                full = score_completion(model, tok, row["context"], row["completion"], keep_logits_only=False)
                diff = max(abs(a["bits"] - b.bits) for a, b in zip(tokens, full))
                result["logits_check_max_diff_bits"] = diff
                max_diff = diff if max_diff is None else max(max_diff, diff)
                checks_left -= 1
            for t in tokens:  # tokens first: a pair counts as done once its result is written
                tokens_out.write(t)
            results_out.write(result)
            print(f"{i:4d}/{len(todo)} {row['task_id']:<24} {row['condition']:<12} "
                  f"{row['context_tokens']:>5}t  em {'Y' if result['em'] else '-'}"
                  f"{'Y' if result['em_standard'] else '-'}  "
                  f"target {result['target_bits']['bits']:6.2f} bits  "
                  f"{result['seconds_score'] + result['seconds_generate']:5.1f} s", flush=True)

    return finish(out, load_seconds=load_seconds, max_diff=max_diff)


def finish(out: Path, *, load_seconds, max_diff) -> int:
    path = out / "results.jsonl"
    results = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    if not results:
        print("no results to summarise", file=sys.stderr)
        return 1
    summary = summarise(results)
    summary["rows"] = len(results)
    summary["load_seconds"] = load_seconds
    summary["peak_gpu_gib"] = (round(torch.cuda.max_memory_allocated() / 1024**3, 2)
                               if torch.cuda.is_available() else None)
    summary["seconds_per_row_mean"] = round(
        sum(r["seconds_score"] + r["seconds_generate"] for r in results) / len(results), 2)
    if max_diff is not None:
        summary["logits_to_keep_max_abs_diff_bits"] = max_diff
    write_json(out / "summary.json", summary)
    report(summary, out)
    return 0


def report(summary: dict, out: Path) -> None:
    conds = summary["conditions"]
    print(f"\n{'condition':<13}{'n':>4}{'EM':>5}{'EM std':>8}{'line bits':>11}"
          f"{'target mean':>13}{'target median':>15}{'not exact':>11}")
    for c, g in conds.items():
        print(f"{c:<13}{g['n']:>4}{g['em']:>5}{g['em_standard']:>8}{g['line_bits_mean']:>11.2f}"
              f"{g['target_bits_mean']:>13.2f}{g['target_bits_median']:>15.2f}{g['target_span_not_exact']:>11}")
    if "paired_vs_none" in summary:
        print("\nPaired against no context (target = '.name' bits; drop = none minus condition)")
        for c, p in summary["paired_vs_none"].items():
            print(f"  {c:<12} n {p['n']:>3}  drop mean {p['target_bits_drop_mean']:6.2f}  "
                  f"median {p['target_bits_drop_median']:6.2f}  lower on {p['tasks_lower']:>3}  "
                  f"EM +{p['em_gained']} -{p['em_lost']}")
    if "oracle_position" in summary:
        o = summary["oracle_position"]
        print(f"\nOracle position (report-only): first = definition at the start of the block, last = next to the cursor")
        print(f"  n {o['n']}  target bits mean first {o['first_target_bits_mean']:.2f} / last {o['last_target_bits_mean']:.2f}"
              f"  (first - last: mean {o['first_minus_last_mean']:.2f}, median {o['first_minus_last_median']:.2f}, "
              f"first higher on {o['tasks_first_higher']})")
        print(f"  EM first {o['em_first']} / last {o['em_last']}  (first only {o['em_first_only']}, "
              f"last only {o['em_last_only']})")
    if "bm25_by_relevant_packed" in summary:
        print("\nbm25 by whether a definition chunk was packed")
        for k, g in summary["bm25_by_relevant_packed"].items():
            if g["n"]:
                print(f"  {k:<11} n {g['n']:>3}  EM {g['em']:>3}  target mean {g['target_bits_mean']:6.2f}")
    if "bm25_by_target_in_retrieved" in summary:
        print("\nbm25 by whether the retrieved block shows the target name")
        for k, g in summary["bm25_by_target_in_retrieved"].items():
            if g["n"]:
                print(f"  {k:<14} n {g['n']:>3}  EM {g['em']:>3}  target mean {g['target_bits_mean']:6.2f}")
    print(f"\nrows {summary['rows']} | load {summary['load_seconds']} s | "
          f"{summary['seconds_per_row_mean']} s per row | peak GPU {summary['peak_gpu_gib']} GiB")
    if "logits_to_keep_max_abs_diff_bits" in summary:
        print(f"logits_to_keep vs full logits, max difference: {summary['logits_to_keep_max_abs_diff_bits']:.5f} bits")
    print(f"saved {out}")


if __name__ == "__main__":
    sys.exit(main())
