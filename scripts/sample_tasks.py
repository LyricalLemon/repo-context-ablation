"""Draw the MVP task sample: one unique, non-straddling task per repository.

AI-written (Claude Code, 26 Nov 2026), disclosed in the AI-use log.

A task is eligible if its definition resolves uniquely (definitions.jsonl,
from scripts/find_definitions.py) and its first answer token does not straddle
the backed-up cursor under either tokeniser (rca.prompt.backed_up_cursor,
rca.surprisal.first_token_straddles). See rca.sampling for the draw.

Usage (lab machine, inside the rca environment; CPU only, tokenisers only):
    python scripts/sample_tasks.py                 # 50 tasks, seed 0
    python scripts/sample_tasks.py --force         # overwrite an existing sample

Output in $FYP/data/cceval/:
    straddles.jsonl        one row per verified task: straddles under qwen / gemma (rewritten)
    mvp_sample.jsonl       the sampled tasks, in draw order (refuses to overwrite without --force)
    mvp_sample_meta.json   run metadata, pool counts, sample mix, definitions.jsonl hash
"""

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path

from rca.data.cceval import latest_rows, load_tasks
from rca.models import get_spec, load_tokenizer
from rca.prompt import backed_up_cursor
from rca.runlog import run_metadata, write_json
from rca.sampling import sample_one_per_repo
from rca.surprisal import first_token_straddles

FYP = Path(os.environ.get("FYP", "/vol/research/Noah_Dias_FYP"))
TOKENIZERS = ("qwen", "gemma")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", default=str(FYP / "benchmarks" / "cceval"))
    ap.add_argument("--data", default=str(FYP / "data" / "cceval"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="mvp_sample", help="output name, without extension")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sample")
    args = ap.parse_args()

    bench, data = Path(args.benchmark), Path(args.data)
    sample_path = data / f"{args.out}.jsonl"
    if sample_path.exists() and not args.force:
        print(f"{sample_path} exists; pass --force to overwrite it", file=sys.stderr)
        return 1

    status = latest_rows(data / "tasks.jsonl", "task_id")
    tasks = [t for t in load_tasks(bench / "python" / "line_completion.jsonl")
             if status.get(t.task_id, {}).get("status") == "ok"]
    defs_path = data / "definitions.jsonl"
    defs_bytes = defs_path.read_bytes()
    defs = {r["task_id"]: r for r in map(json.loads, defs_bytes.decode("utf-8").splitlines())}
    missing = [t.task_id for t in tasks if t.task_id not in defs]
    if missing:
        print(f"{len(missing)} verified tasks have no definitions row; rerun find_definitions.py",
              file=sys.stderr)
        return 1
    print(f"{len(tasks)} verified tasks")

    straddles = {t.task_id: {} for t in tasks}
    for key in TOKENIZERS:
        tok = load_tokenizer(key)
        for t in tasks:
            straddles[t.task_id][key] = first_token_straddles(tok, *backed_up_cursor(t.prompt, t.groundtruth))
        print(f"  {key}: {sum(s[key] for s in straddles.values())} straddle")
    with open(data / "straddles.jsonl", "w", encoding="utf-8") as fh:
        for t in sorted(tasks, key=lambda t: t.task_id):
            fh.write(json.dumps({"task_id": t.task_id, **straddles[t.task_id]}) + "\n")

    sets = {k: {tid for tid, s in straddles.items() if s[k]} for k in TOKENIZERS}
    unique = [defs[t.task_id] for t in tasks if defs[t.task_id]["status"] == "unique"]
    pool = [r for r in unique if not any(straddles[r["task_id"]].values())]
    sample = sample_one_per_repo(pool, args.n, args.seed)

    with open(sample_path, "w", encoding="utf-8") as fh:
        for r in sample:
            fh.write(json.dumps(r) + "\n")

    summary = {
        "verified_tasks": len(tasks),
        "straddles": {k: len(v) for k, v in sets.items()},
        "straddle_sets_identical": len({frozenset(v) for v in sets.values()}) == 1,
        "unique_tasks": len(unique),
        "unique_straddling": len(unique) - len(pool),
        "eligible_tasks": len(pool),
        "eligible_repositories": len({r["repo_id"] for r in pool}),
        "sampled": len(sample),
        "sampled_repositories": len({r["repo_id"] for r in sample}),
        "sample_by_kind": dict(collections.Counter(r["kind"] for r in sample).most_common()),
        "sample_by_receiver_kind": dict(collections.Counter(r["receiver_kind"] for r in sample).most_common()),
    }
    config = {
        "script": "sample_tasks.py", **vars(args),
        "definitions_sha256": hashlib.sha256(defs_bytes).hexdigest(),
        "tokenizers": {k: {"name": get_spec(k).name, "revision": get_spec(k).revision} for k in TOKENIZERS},
    }
    write_json(data / f"{args.out}_meta.json", {**run_metadata(config, seed=args.seed), "summary": summary})

    for k, v in summary.items():
        print(f"  {k}: {v}")
    print()
    for i, r in enumerate(sample, 1):
        print(f"  {i:2d}. {r['task_id']:24s} {r['repo_id']:45s} {r['target']:28s} {r['kind']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
