"""Run one model on every prompt of a prompt file: surprisal, greedy generation and exact match.

AI-written (Claude Code, 9 Dec 2026; --experiment and shared prompt files added
18 Dec 2026 for the pilot; models with an identical tokeniser added 21 Dec 2026;
newline stop, context reuse and optional benchmark cursor added 22 Dec 2026), disclosed in the AI-use log.
See rca.mvp for what is measured on each row.

Since 22 Dec 2026 generation stops at the first newline, the benchmark's own cursor
is off, and models without sliding-window layers read each context once for both
scoring and generation (rca.cached). The MVP and pilot runs of record used
--standard-cursor --full-generation --no-shared-context.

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

    # How far does sharing the context move the bits? Scores the first K rows both ways.
    python scripts/run_mvp.py --model qwen --limit 5 --check-shared-context 30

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

from rca.cached import SharedContext, supports_shared_context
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
    ap.add_argument("--experiment", default="mvp", help="run folder group under $FYP/runs/ (mvp, pilot, main)")
    ap.add_argument("--prompts", help="prompt file (default: $FYP/data/cceval/mvp_prompts_<model>.jsonl)")
    ap.add_argument("--limit", type=int, help="only the first N tasks (all their conditions)")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--check-logits-to-keep", type=int, default=0, metavar="K",
                    help="also score the first K rows with full logits and report the largest difference")
    ap.add_argument("--standard-cursor", action="store_true",
                    help="also generate from the benchmark's own cursor (em_standard); about doubles the generation")
    ap.add_argument("--full-generation", action="store_true",
                    help="generate --max-new-tokens tokens instead of stopping at the first newline")
    ap.add_argument("--no-shared-context", action="store_true",
                    help="read the context separately for scoring and generation, as the pilot did")
    ap.add_argument("--check-shared-context", type=int, default=0, metavar="K",
                    help="also score the first K rows without context reuse and report the largest difference")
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

    # Settings that change how a row is computed; a resumed run must use the same ones.
    settings = {"standard_cursor": args.standard_cursor, "stop_at_newline": not args.full_generation,
                "shared_context": not args.no_shared_context}
    spec = get_spec(args.model)
    git = git_state()
    if git["dirty"]:
        print("warning: uncommitted changes in the repository; meta.json records dirty=true")

    if args.resume:
        out = Path(args.resume)
        meta = json.loads((out / "meta.json").read_text())
        try:
            check_resume(meta, prompts_sha256=prompts_sha, model=args.model,
                         max_new_tokens=args.max_new_tokens, commit=git["commit"], settings=settings)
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
            "check_shared_context": args.check_shared_context, **settings,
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
        return finish(out, load_seconds=None)

    torch.manual_seed(SEED)
    tok = load_tokenizer(args.model)
    t0 = time.time()
    model = load_model(args.model)
    load_seconds = round(time.time() - t0, 1)
    print(f"{spec.name} loaded in {load_seconds:.0f} s")

    def score_alone(context: str, completion: str):
        return score_completion(model, tok, context, completion)

    def generate_alone(prompt: str) -> str:
        return greedy_continuation(model, tok, prompt, args.max_new_tokens,
                                   stop_at_newline=settings["stop_at_newline"])

    shared = None
    if settings["shared_context"] and supports_shared_context(model):
        shared = SharedContext(model, tok, args.max_new_tokens, settings["stop_at_newline"])
    score = shared.score if shared else score_alone
    generate = shared.generate if shared else generate_alone
    print(f"context read {'once' if shared else 'separately'} for scoring and generation")

    checks = {"logits_to_keep_max_abs_diff_bits": None, "shared_context_max_abs_diff_bits": None}
    checks_left, shared_left = args.check_logits_to_keep, args.check_shared_context if shared else 0

    def largest_diff(name: str, tokens: list[dict], other) -> float:
        diff = max(abs(a["bits"] - b.bits) for a, b in zip(tokens, other, strict=True))
        checks[name] = diff if checks[name] is None else max(checks[name], diff)
        return diff

    with JsonlWriter(out / "tokens.jsonl") as tokens_out, JsonlWriter(out / "results.jsonl") as results_out:
        for i, row in enumerate(todo, 1):
            result, tokens = run_row(row, score=score, generate=generate, standard_cursor=args.standard_cursor)
            if checks_left > 0:
                full = score_completion(model, tok, row["context"], row["completion"], keep_logits_only=False)
                result["logits_check_max_diff_bits"] = largest_diff("logits_to_keep_max_abs_diff_bits", tokens, full)
                checks_left -= 1
            if shared_left > 0:
                alone = score_alone(row["context"], row["completion"])
                result["shared_check_max_diff_bits"] = largest_diff("shared_context_max_abs_diff_bits", tokens, alone)
                result["shared_check_same_text"] = generate_alone(row["context"]) == result["generated_raw"]
                shared_left -= 1
            for t in tokens:  # tokens first: a pair counts as done once its result is written
                tokens_out.write(t)
            results_out.write(result)
            print(f"{i:4d}/{len(todo)} {row['task_id']:<24} {row['condition']:<12} "
                  f"{row['context_tokens']:>5}t  em {'Y' if result['em'] else '-'}"
                  f"{'' if result['em_standard'] is None else 'Y' if result['em_standard'] else '-'}  "
                  f"target {result['target_bits']['bits']:6.2f} bits  "
                  f"{result['seconds_score'] + result['seconds_generate']:5.1f} s", flush=True)

    if shared:
        checks["shared_context_fallbacks"] = shared.fallbacks
    return finish(out, load_seconds=load_seconds, checks=checks)


def finish(out: Path, *, load_seconds, checks: dict | None = None) -> int:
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
    summary.update({k: v for k, v in (checks or {}).items() if v is not None})
    texts = [r["shared_check_same_text"] for r in results if "shared_check_same_text" in r]
    if texts:
        summary["shared_context_same_text"] = f"{sum(texts)}/{len(texts)}"
    write_json(out / "summary.json", summary)
    report(summary, out)
    return 0


def report(summary: dict, out: Path) -> None:
    conds = summary["conditions"]
    print(f"\n{'condition':<13}{'n':>4}{'EM':>5}{'EM std':>8}{'line bits':>11}"
          f"{'target mean':>13}{'target median':>15}{'not exact':>11}")
    for c, g in conds.items():
        em_standard = "-" if g["em_standard"] is None else g["em_standard"]
        print(f"{c:<13}{g['n']:>4}{g['em']:>5}{em_standard:>8}{g['line_bits_mean']:>11.2f}"
              f"{g['target_bits_mean']:>13.2f}{g['target_bits_median']:>15.2f}{g['target_span_not_exact']:>11}")
    if "paired_vs_none" in summary:
        print("\nPaired against no context (target = '.name' bits; drop = none minus condition)")
        for c, p in summary["paired_vs_none"].items():
            if not p["n"]:  # means are None (a file cut to a few rows)
                print(f"  {c:<12} no task has both a {c} and a none row")
                continue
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
    if "shared_context_max_abs_diff_bits" in summary:
        print(f"shared vs separate context, max difference: {summary['shared_context_max_abs_diff_bits']:.5f} bits; "
              f"same greedy text on {summary['shared_context_same_text']}")
    if summary.get("shared_context_fallbacks"):
        print(f"context tokens changed with the completion on {summary['shared_context_fallbacks']} rows; "
              "those were scored separately")
    print(f"saved {out}")


if __name__ == "__main__":
    sys.exit(main())
