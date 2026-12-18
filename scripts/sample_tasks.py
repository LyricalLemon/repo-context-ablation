"""Draw a task sample: one unique, non-straddling task per repository.

AI-written (Claude Code, 26 Nov 2026; --gates added 18 Dec 2026 for the pilot),
disclosed in the AI-use log.

A task is eligible if its definition resolves uniquely (definitions.jsonl,
from scripts/find_definitions.py) and its first answer token does not straddle
the backed-up cursor under either tokeniser (rca.prompt.backed_up_cursor,
rca.surprisal.first_token_straddles). See rca.sampling for the draw.

Usage (lab machine, inside the rca environment; CPU only, tokenisers only):
    python scripts/sample_tasks.py                 # 50 tasks, seed 0
    python scripts/sample_tasks.py --force         # overwrite an existing sample
    python scripts/sample_tasks.py --gates configs/pilot_gates.toml --out pilot_sample

With --gates, the seed and the sample whose repositories are excluded come from
the file's [sample] table, and the script refuses to draw unless that file is
committed and unchanged: the pilot sample can only follow the gate margins.

Output in $FYP/data/cceval/:
    straddles.jsonl        one row per verified task: straddles under qwen / gemma
                           (written if absent; if present it must match, otherwise the script stops)
    <out>.jsonl            the sampled tasks, in draw order (refuses to overwrite without --force)
    <out>_meta.json        run metadata, pool counts, sample mix, definitions.jsonl hash,
                           and with --gates the gates file's hash and commit and the exclusion
"""

import argparse
import collections
import hashlib
import json
import os
import sys
import tomllib
from pathlib import Path

from rca.data.cceval import latest_rows, load_tasks
from rca.models import get_spec, load_tokenizer
from rca.prompt import backed_up_cursor
from rca.runlog import committed_file, run_metadata, write_json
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
    ap.add_argument("--gates", help="pilot gates file: take the seed and the excluded sample from [sample]")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sample")
    args = ap.parse_args()

    bench, data = Path(args.benchmark), Path(args.data)
    sample_path = data / f"{args.out}.jsonl"
    if sample_path.exists() and not args.force:
        print(f"{sample_path} exists; pass --force to overwrite it", file=sys.stderr)
        return 1

    gates, exclude_repos = None, set()
    if args.gates:
        gates_path = Path(args.gates)
        state = committed_file(gates_path)
        if not state["committed"]:
            print(f"{gates_path} is not committed, or has uncommitted changes; commit the gate "
                  "margins before drawing the pilot sample", file=sys.stderr)
            return 1
        table = tomllib.loads(gates_path.read_text(encoding="utf-8"))["sample"]
        args.seed = table["seed"]
        excl_path = data / f"{table['exclude_sample']}.jsonl"
        excl_bytes = excl_path.read_bytes()
        exclude_repos = {json.loads(x)["repo_id"] for x in excl_bytes.decode("utf-8").splitlines()}
        gates = {
            "file": str(gates_path),
            "sha256": hashlib.sha256(gates_path.read_bytes()).hexdigest(),
            "commit": state["commit"],
            "commit_date": state["date"],
            "exclude_sample": table["exclude_sample"],
            "exclude_sample_sha256": hashlib.sha256(excl_bytes).hexdigest(),
            "excluded_repositories": len(exclude_repos),
        }
        print(f"gates {gates_path} committed in {state['commit'][:7]} ({state['date']}); "
              f"seed {args.seed}; excluding {len(exclude_repos)} repositories of {table['exclude_sample']}")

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
    straddles_text = "".join(json.dumps({"task_id": t.task_id, **straddles[t.task_id]}) + "\n"
                             for t in sorted(tasks, key=lambda t: t.task_id))
    straddles_path = data / "straddles.jsonl"
    if not straddles_path.exists():
        straddles_path.write_text(straddles_text, encoding="utf-8")
    elif straddles_path.read_text(encoding="utf-8") != straddles_text:
        print(f"{straddles_path} differs from the straddles computed now (tokeniser or tasks changed?); "
              "not overwriting it", file=sys.stderr)
        return 1

    sets = {k: {tid for tid, s in straddles.items() if s[k]} for k in TOKENIZERS}
    unique = [defs[t.task_id] for t in tasks if defs[t.task_id]["status"] == "unique"]
    pool = [r for r in unique if not any(straddles[r["task_id"]].values())]
    sample = sample_one_per_repo(pool, args.n, args.seed, exclude_repos=exclude_repos)
    assert not {r["repo_id"] for r in sample} & exclude_repos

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
        "eligible_tasks_after_exclusion": sum(r["repo_id"] not in exclude_repos for r in pool),
        "eligible_repositories_after_exclusion": len({r["repo_id"] for r in pool} - exclude_repos),
        "sampled": len(sample),
        "sampled_repositories": len({r["repo_id"] for r in sample}),
        "sample_by_kind": dict(collections.Counter(r["kind"] for r in sample).most_common()),
        "sample_by_receiver_kind": dict(collections.Counter(r["receiver_kind"] for r in sample).most_common()),
    }
    config = {
        "script": "sample_tasks.py", **vars(args),
        "definitions_sha256": hashlib.sha256(defs_bytes).hexdigest(),
        "gates": gates,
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
