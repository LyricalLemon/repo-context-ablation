"""Build prompts for a task sample: every task under every condition.

AI-written (Claude Code, 4 Dec 2026; pilot options added 18 Dec 2026), disclosed
in the AI-use log. See rca.packer for the packing rules and rca.conditions for
the conditions and the native format.

Usage (lab machine, inside the rca environment; CPU only, tokenisers only):
    python scripts/build_prompts.py                 # MVP: Qwen tokeniser, four conditions, budgets 2048 / 2048
    python scripts/build_prompts.py --force         # overwrite existing prompts

    # Pilot (decided 18 Dec 2026): one plain file for both models, budgets counted
    # with Qwen's tokeniser and Gemma's counts recorded; a native file for Qwen.
    python scripts/build_prompts.py --sample pilot_sample --out pilot_prompts \
        --conditions none,random,bm25,oracle,oracle_first,oracle_last \
        --native-conditions none,random,bm25,oracle --count-also gemma

Output in $FYP/data/cceval/ (or --out-dir; refuses to overwrite without --force):
    without --out:  mvp_prompts_<model>.jsonl, _meta.json, _check.md
    with --out X:   X_plain.jsonl, X_plain_meta.json, X_plain_check.md, and with
                    --native-conditions X_native.jsonl, X_native_meta.json, X_native_check.md
The meta records prompt_format, budget_tokenizer and for_models (the models
scripts/run_mvp.py may run on the file).
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

from rca.chunking import split_lines
from rca.conditions import ALL_CONDITIONS, CONDITIONS, PILOT_CONDITIONS, Config, build_task_prompts, mentions
from rca.data.cceval import latest_rows, load_tasks
from rca.models import get_spec, load_tokenizer
from rca.packer import count_tokens
from rca.prompt import native_header, render_snippets
from rca.repo import read_py_files
from rca.runlog import run_metadata, write_json
from rca.symbols import DefSite, oracle_snippet

FYP = Path(os.environ.get("FYP", "/vol/research/Noah_Dias_FYP"))
CHECK_TASKS = 2
CURRENT_HEADER = {"plain": "# file: ", "native": "<|file_sep|>"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def conditions_arg(text: str) -> tuple[str, ...]:
    conds = tuple(c for c in text.split(",") if c)
    unknown = set(conds) - set(ALL_CONDITIONS)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown conditions {sorted(unknown)}; choose from {ALL_CONDITIONS}")
    return conds


def chunk_text(chunk_id: str, files: dict[str, str]) -> tuple[str, str]:
    """(path, text) of a chunk from its id "<path>:<start>-<end>" (0-based, end exclusive)."""
    path, _, span = chunk_id.rpartition(":")
    start, end = map(int, span.split("-"))
    return path, "".join(split_lines(files[path])[start:end])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", default=str(FYP / "benchmarks" / "cceval"))
    ap.add_argument("--data", default=str(FYP / "data" / "cceval"))
    ap.add_argument("--out-dir", help="where to write (default: --data)")
    ap.add_argument("--sample", default="mvp_sample", help="sample name, without extension")
    ap.add_argument("--out", help="output name; files get _plain / _native (default: mvp_prompts_<model>)")
    ap.add_argument("--model", default="qwen", help="whose tokeniser counts the budgets")
    ap.add_argument("--conditions", type=conditions_arg, default=CONDITIONS)
    ap.add_argument("--native-conditions", type=conditions_arg, default=(),
                    help="also build these in Qwen's native format (needs --out and --model qwen)")
    ap.add_argument("--count-also", default="", help="comma-separated models whose token counts are recorded")
    ap.add_argument("--budget", type=int, default=Config.budget)
    ap.add_argument("--prefix-budget", type=int, default=Config.prefix_budget)
    ap.add_argument("--query-lines", type=int, default=Config.query_lines)
    ap.add_argument("--seed", type=int, default=Config.seed)
    ap.add_argument("--force", action="store_true", help="overwrite existing prompts")
    args = ap.parse_args()

    count_also = tuple(m for m in args.count_also.split(",") if m and m != args.model)
    if args.native_conditions and (args.out is None or args.model != "qwen"):
        print("--native-conditions needs --out and --model qwen", file=sys.stderr)
        return 1
    if set(args.native_conditions) - set(args.conditions):
        print("every native condition must also be in --conditions (they share snippets)", file=sys.stderr)
        return 1

    data = Path(args.data)
    out_dir = Path(args.out_dir or data)
    if args.out is None:
        names = {"plain": f"mvp_prompts_{args.model}"}
    else:
        names = {"plain": f"{args.out}_plain"}
        if args.native_conditions:
            names["native"] = f"{args.out}_native"
    for name in names.values():
        if (out_dir / f"{name}.jsonl").exists() and not args.force:
            print(f"{out_dir / name}.jsonl exists; pass --force to overwrite it", file=sys.stderr)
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
    slugs = {k: r["slug"] for k, r in latest_rows(data / "manifest.jsonl", "repo_id").items()}
    cfg = Config(budget=args.budget, prefix_budget=args.prefix_budget,
                 query_lines=args.query_lines, seed=args.seed)
    tok = load_tokenizer(args.model)
    others = {m: load_tokenizer(m) for m in count_also}

    rows = {fmt: [] for fmt in names}
    for i, srow in enumerate(sample, 1):
        task = tasks[srow["task_id"]]
        files = read_py_files(data / "repos" / task.repo_id).files
        repo_name = slugs[task.repo_id] if args.native_conditions else None
        task_rows = build_task_prompts(task, srow, files, tok, cfg, conditions=args.conditions,
                                       repo_name=repo_name, native_conditions=args.native_conditions)
        check_task_rows(task_rows, task, srow, files, tok, cfg, repo_name)
        for r in task_rows:
            if r["prompt_format"] == "plain" and others:
                block = r["context"][r["block_offset"]:r["block_offset"] + r["retrieved_chars"]]
                prefix = r["context"][len(r["context"]) - r["prefix_chars"]:]
                r["tokens_by_model"] = {m: {"context": count_tokens(t, r["context"]),
                                            "retrieved": count_tokens(t, block),
                                            "prefix": count_tokens(t, prefix)} for m, t in others.items()}
            rows[r["prompt_format"]].append(r)
        print(f"  {i:2d}/{len(sample)} {task.task_id}: " + ", ".join(
            f"{r['condition']}{'/n' if r['prompt_format'] == 'native' else ''} {r['retrieved_tokens']}"
            for r in task_rows))

    for fmt, name in names.items():
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows[fmt]:
                fh.write(json.dumps(r) + "\n")
        summary = summarise(rows[fmt], cfg)
        config = {
            "script": "build_prompts.py", **vars(args), "settings": cfg.to_dict(),
            "sample_sha256": sha256(sample_path), "definitions_sha256": defs_hash,
            "prompt_format": fmt,
            "budget_tokenizer": args.model,
            "for_models": [args.model] + (list(count_also) if fmt == "plain" else []),
        }
        write_json(out_dir / f"{name}_meta.json",
                   {**run_metadata(config, model_spec=get_spec(args.model), seed=args.seed), "summary": summary})
        (out_dir / f"{name}_check.md").write_text(check_report(rows[fmt], sample[:CHECK_TASKS], fmt),
                                                  encoding="utf-8")
        print(f"\n{name}.jsonl ({fmt}, {len(rows[fmt])} rows)")
        print(json.dumps(summary, indent=2))
    return 0


def check_task_rows(task_rows: list[dict], task, srow: dict, files: dict[str, str], tok, cfg: Config,
                    repo_name: str | None) -> None:
    """Independent checks from the saved text, for every row of one task."""
    by = {(r["prompt_format"], r["condition"]): r for r in task_rows}
    target = srow["target"]
    for r in task_rows:
        fmt, tid = r["prompt_format"], r["task_id"]
        block = r["context"][r["block_offset"]:r["block_offset"] + r["retrieved_chars"]]
        prefix = r["context"][len(r["context"]) - r["prefix_chars"]:]
        assert count_tokens(tok, block) == r["retrieved_tokens"] <= cfg.budget, tid
        assert count_tokens(tok, prefix) == r["prefix_tokens"] <= cfg.prefix_budget, tid
        assert r["context"].endswith(f"{CURRENT_HEADER[fmt]}{task.file}\n" + prefix), tid
        assert (r["context"] + r["completion"]).endswith("." + task.groundtruth + "\n"), tid
        if fmt == "native":
            assert r["context"].startswith(native_header(repo_name)), tid
            plain = by[("plain", r["condition"])]  # same snippets, different format
            for k in ("chunks", "n_spans", "prefix_chars", "oracle_lines_dropped", "filler_tokens"):
                assert r[k] == plain[k], (tid, k)
        if r["condition"] == "random":  # decided 9 Dec 2026: random never shows the target name
            assert not mentions(target, block), tid
        if r["condition"] in ("random",) + PILOT_CONDITIONS:  # filler: no name, checked on the chunk text
            for cid in r["chunks"]:
                path, text = chunk_text(cid, files)
                assert not mentions(target, text) and not mentions(target, path), (tid, cid)
    for fmt in ("plain", "native"):
        first, last = by.get((fmt, "oracle_first")), by.get((fmt, "oracle_last"))
        if first and last:
            assert first["chunks"] == last["chunks"], first["task_id"]
            assert first["filler_tokens"] == last["filler_tokens"], first["task_id"]
    if ("plain", "oracle_first") in by and by[("plain", "oracle_first")]["oracle_lines_dropped"] == 0:
        # the whole definition sits at each end of the block
        oracle_block = render_snippets([oracle_snippet(DefSite.from_dict(srow["primary"]), files)])
        for cond, at_end in (("oracle_first", str.startswith), ("oracle_last", str.endswith)):
            r = by[("plain", cond)]
            assert at_end(r["context"][:r["retrieved_chars"]], oracle_block), (r["task_id"], cond)


def _stats(values: list[float]) -> dict:
    return {"mean": round(statistics.mean(values), 1), "min": min(values), "max": max(values)}


def summarise(rows: list[dict], cfg: Config) -> dict:
    present = [c for c in ALL_CONDITIONS if any(r["condition"] == c for r in rows)]
    by = {c: [r for r in rows if r["condition"] == c] for c in present}
    n = len(by[present[0]])
    out = {
        "rows": len(rows),
        "tasks": n,
        "retrieved_tokens": {c: _stats([r["retrieved_tokens"] for r in rs]) for c, rs in by.items()},
        "context_tokens_max": max(r["context_tokens"] for r in rows),
        "target_in_retrieved": {c: sum(r["target_in_retrieved"] for r in rs) for c, rs in by.items()},
        "prefixes_cut": sum(r["prefix_lines_dropped"] > 0 or r["prefix_mid_line"] for r in by[present[0]]),
        "prefixes_cut_mid_line": sum(r["prefix_mid_line"] for r in by[present[0]]),
    }
    if "oracle" in by:
        out["oracles_cut"] = sum(r["oracle_lines_dropped"] > 0 for r in by["oracle"])
    if "bm25" in by:
        bm25 = by["bm25"]
        ranks = [r["first_relevant_rank"] for r in bm25]
        out["bm25"] = {
            # a task counts as found at k if any relevant chunk is in the top k
            "hit_at_k": {k: sum(x is not None and x <= k for x in ranks) / n for k in (1, 5, 10)},
            "mrr": round(sum(1 / x for x in ranks if x) / n, 4),
            "never_ranked": sum(x is None for x in ranks),
            "relevant_packed": sum(r["relevant_packed"] for r in bm25),
            "chunks_packed_mean": round(statistics.mean(len(r["chunks"]) for r in bm25), 1),
            "spans_mean": round(statistics.mean(r["n_spans"] for r in bm25), 1),
        }
    if "random" in by:
        out["random"] = {
            "relevant_packed": sum(r["relevant_packed"] for r in by["random"]),
            "chunks_packed_mean": round(statistics.mean(len(r["chunks"]) for r in by["random"]), 1),
            "spans_mean": round(statistics.mean(r["n_spans"] for r in by["random"]), 1),
        }
    if "oracle_first" in by:
        first = by["oracle_first"]
        out["oracle_position"] = {
            "oracle_tokens": _stats([r["oracle_tokens"] for r in first]),
            "filler_tokens": _stats([r["filler_tokens"] for r in first]),
            "filler_chunks_mean": round(statistics.mean(len(r["chunks"]) for r in first), 1),
            "no_filler": sum(not r["chunks"] for r in first),
        }
    if rows[0].get("prompt_format") == "native":
        out["header_tokens"] = _stats([r["header_tokens"] for r in rows])
    others = sorted({m for r in rows for m in r.get("tokens_by_model", {})})
    if others:
        out["tokens_by_model"] = {
            m: {"context": _stats([r["tokens_by_model"][m]["context"] for r in rows]),
                "retrieved": {c: _stats([r["tokens_by_model"][m]["retrieved"] for r in rs]) for c, rs in by.items()},
                "prefix": _stats([r["tokens_by_model"][m]["prefix"] for r in rows])}
            for m in others}
    out["budget"] = cfg.budget
    out["prefix_budget"] = cfg.prefix_budget
    return out


def check_report(rows: list[dict], sample: list[dict], fmt: str) -> str:
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    out = [f"# Prompts ({fmt} format): check by eye\n",
           f"All conditions ({', '.join(conds)}) for the first tasks of the sample. "
           "The completion follows `⟨COMPLETION⟩`.\n"]
    for srow in sample:
        out.append(f"## {srow['task_id']} ({srow['repo_id']})\n")
        out.append(f"Target `{srow['target']}` ({srow['kind']}), defined in `{srow['primary']['file']}` "
                   f"line {srow['primary']['line'] + 1}.\n")
        for r in rows:
            if r["task_id"] != srow["task_id"]:
                continue
            out.append(f"### {r['condition']}\n")
            extra = ""
            if r.get("filler_tokens") is not None:
                extra = f"; oracle {r['oracle_tokens']} tokens, filler {r['filler_tokens']}"
            if r.get("tokens_by_model"):
                extra += "; " + ", ".join(f"{m}: context {t['context']}, retrieved {t['retrieved']}"
                                          for m, t in r["tokens_by_model"].items())
            out.append(f"- retrieved {r['retrieved_tokens']} tokens, prefix {r['prefix_tokens']}, "
                       f"context {r['context_tokens']}; chunks {len(r['chunks'])} in {r['n_spans']} span(s); "
                       f"relevant packed: {r['relevant_packed']}; first relevant rank: {r['first_relevant_rank']}"
                       f"{extra}\n")
            out.append("```python\n" + r["context"] + "⟨COMPLETION⟩" + r["completion"] + "```\n")
    return "\n".join(out)


if __name__ == "__main__":
    sys.exit(main())
