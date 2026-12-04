"""Find where each verified CrossCodeEval task's target name is defined.

AI-written (Claude Code, 26 Nov 2026), disclosed in the AI-use log.
See rca.symbols for the definition rules and the statuses.

Usage (lab machine, inside the rca environment; CPU only, a few minutes):
    python scripts/find_definitions.py
    python scripts/find_definitions.py --show 20     # also print 20 random unique tasks

Output in $FYP/data/cceval/ (rewritten on each run):
    definitions.jsonl          one row per verified task, with its status and sites
    definitions_summary.json   counts by status, kind and receiver kind
    definitions_meta.json      run metadata (git commit, host, settings)
    definitions_check.md       with --show: the tasks printed for the precision check
"""

import argparse
import collections
import json
import os
import random
import sys
import time
from pathlib import Path

from rca.data.cceval import latest_rows, load_tasks
from rca.repo import read_py_files
from rca.runlog import run_metadata, write_json
from rca.symbols import STATUSES, RepoSymbols, oracle_snippet, resolve

FYP = Path(os.environ.get("FYP", "/vol/research/Noah_Dias_FYP"))
SHOW_LINES = 40  # oracle text longer than this is shortened in the check report only


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", default=str(FYP / "benchmarks" / "cceval"))
    ap.add_argument("--data", default=str(FYP / "data" / "cceval"))
    ap.add_argument("--show", type=int, default=0, help="print this many random unique tasks (seed 0)")
    args = ap.parse_args()

    bench, data = Path(args.benchmark), Path(args.data)
    status = latest_rows(data / "tasks.jsonl", "task_id")
    tasks = [t for t in load_tasks(bench / "python" / "line_completion.jsonl")
             if status.get(t.task_id, {}).get("status") == "ok"]
    by_repo = collections.defaultdict(list)
    for t in tasks:
        by_repo[t.repo_id].append(t)
    print(f"{len(tasks)} verified tasks in {len(by_repo)} repositories")

    write_json(data / "definitions_meta.json", run_metadata({"script": "find_definitions.py", **vars(args)}))

    t0 = time.time()
    rows, shown_pool = [], []
    unparsable, undecodable, not_regular = [], [], []
    for repo_id in sorted(by_repo):
        repo = read_py_files(data / "repos" / repo_id)
        symbols = RepoSymbols.from_files(repo.files)
        unparsable += [f"{repo_id}/{p}" for p in symbols.unparsable]
        undecodable += [f"{repo_id}/{p}" for p in repo.undecodable]
        not_regular += [f"{repo_id}/{p}" for p in repo.not_regular]
        for t in sorted(by_repo[repo_id], key=lambda t: t.task_id):
            res = resolve(symbols, t.file, t.prompt, t.groundtruth)
            rows.append({"task_id": t.task_id, "repo_id": repo_id, "file": t.file, **res.to_dict()})
            if res.status == "unique":
                shown_pool.append((t, res, oracle_snippet(res.primary, repo.files)))

    with open(data / "definitions.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    unique = [r for r in rows if r["status"] == "unique"]
    summary = {
        "tasks": len(rows),
        "by_status": {s: sum(r["status"] == s for r in rows) for s in STATUSES},
        "unique_by_kind": dict(collections.Counter(r["kind"] for r in unique).most_common()),
        "unique_by_receiver_kind": dict(collections.Counter(r["receiver_kind"] for r in unique).most_common()),
        "repositories_with_unique": len({r["repo_id"] for r in unique}),
        "unique_with_several_sites": sum(len(r["sites"]) > 1 for r in unique),
        "files_unparsable": len(unparsable),
        "files_undecodable": len(undecodable),
        "paths_not_regular": not_regular,
        "unparsable_files": unparsable,
        "seconds": round(time.time() - t0, 1),
    }
    write_json(data / "definitions_summary.json", summary)
    for k, v in summary.items():
        if k != "unparsable_files":
            print(f"  {k}: {v}")

    if args.show:
        rng = random.Random(0)
        sample = rng.sample(shown_pool, min(args.show, len(shown_pool)))
        text = check_report(sample)
        (data / "definitions_check.md").write_text(text, encoding="utf-8")
        print(text)


def check_report(sample) -> str:
    """Markdown for checking resolutions by eye: prompt tail, ground truth, oracle text."""
    out = ["# Definition finder: precision check\n",
           "Random unique tasks (seed 0). For each: is the oracle text the definition "
           "the ground truth's first name refers to?\n"]
    for i, (t, res, (path, text)) in enumerate(sample, 1):
        tail = "".join(t.prompt.splitlines(keepends=True)[-6:])
        out.append(f"## {i}. {t.task_id} ({t.repo_id})\n")
        out.append(f"- current file: `{t.file}`")
        out.append(f"- target `{res.target}`, receiver `{res.receiver}` ({res.receiver_kind}), "
                   f"kind {res.kind}, {len(res.sites)} site(s)")
        out.append(f"- defined in `{path}` line {res.primary.line + 1}\n")
        out.append("Prompt tail and ground truth (after `⟨GT⟩`):\n")
        out.append("```python\n" + tail + "⟨GT⟩" + t.groundtruth + "\n```\n")
        lines = text.splitlines(keepends=True)
        if len(lines) > SHOW_LINES:
            text = "".join(lines[:SHOW_LINES]) + f"# ... {len(lines) - SHOW_LINES} more lines\n"
        out.append("Oracle text:\n")
        out.append("```python\n" + text + "```\n")
    return "\n".join(out)


if __name__ == "__main__":
    sys.exit(main())
