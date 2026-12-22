"""Write the main study's task set: every eligible task not used in the MVP or pilot.

AI-written (Claude Code, 22 Dec 2026), disclosed in the AI-use log.

Eligibility is the pilot's rule: the definition resolves uniquely (definitions.jsonl)
and the first answer token does not straddle the cursor (straddles.jsonl). Nothing is
drawn at random. The script refuses to write unless configs/main_design.toml says
status = "final" and is committed, and unless the counts are those in the design.

Usage (lab machine, CPU only):
    python scripts/make_main_set.py --dry-run     # counts only, any status
    python scripts/make_main_set.py

Output in $FYP/data/cceval/ (refuses to overwrite without --force):
    main_sample.jsonl        definitions rows, by task ID, plus new_repository
    main_sample_meta.json    run metadata, counts, and the hashes of the inputs and the design
"""

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path

from rca.design import load_design
from rca.runlog import committed_file, run_metadata, write_json

FYP = Path(os.environ.get("FYP", "/vol/research/Noah_Dias_FYP"))
ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def main_set(definitions: list[dict], straddles: list[dict], used: list[dict]) -> list[dict]:
    """Eligible rows not in `used`, by task ID, each marked with whether its repository is new."""
    straddling = {r["task_id"] for r in straddles if any(v for k, v in r.items() if k != "task_id")}
    tasks, repos = {r["task_id"] for r in used}, {r["repo_id"] for r in used}
    rows = [r for r in definitions if r["status"] == "unique" and r["task_id"] not in straddling | tasks]
    return [{**r, "new_repository": r["repo_id"] not in repos} for r in sorted(rows, key=lambda r: r["task_id"])]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=FYP / "data" / "cceval")
    ap.add_argument("--design", type=Path, default=ROOT / "configs" / "main_design.toml")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    design, state = load_design(args.design), committed_file(args.design)
    names = [f"{s}.jsonl" for s in design["tasks"]["exclude_samples"]]
    rows = main_set(read(args.data / "definitions.jsonl"), read(args.data / "straddles.jsonl"),
                    [r for n in names for r in read(args.data / n)])
    new = [r for r in rows if r["new_repository"]]
    per_repo = collections.Counter(r["repo_id"] for r in rows)
    summary = {
        "tasks": len(rows), "repositories": len(per_repo), "largest_repository": max(per_repo.values()),
        "new_repository_tasks": len(new), "new_repositories": len({r["repo_id"] for r in new}),
        "by_kind": dict(collections.Counter(r["kind"] for r in rows).most_common()),
    }
    print(json.dumps(summary, indent=2))
    want = (design["tasks"]["n_tasks"], design["tasks"]["n_repositories"])
    if (len(rows), len(per_repo)) != want:
        print(f"the design says {want[0]} tasks in {want[1]} repositories", file=sys.stderr)
        return 1
    if args.dry_run:
        return 0
    if design["status"] != "final" or not state["committed"]:
        print(f"{args.design.name} must say status = \"final\" and be committed before the main set is written "
              f"(status {design['status']}, committed {state['committed']})", file=sys.stderr)
        return 1
    out = args.data / "main_sample.jsonl"
    if out.exists() and not args.force:
        print(f"{out} exists; pass --force to overwrite it", file=sys.stderr)
        return 1
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    config = {
        "script": "make_main_set.py", "definitions_sha256": sha(args.data / "definitions.jsonl"),
        "straddles_sha256": sha(args.data / "straddles.jsonl"),
        "excluded_samples_sha256": {n: sha(args.data / n) for n in names},
        "design": {"file": str(args.design), "sha256": sha(args.design), "commit": state["commit"],
                   "commit_date": state["date"]},
    }
    write_json(args.data / "main_sample_meta.json", {**run_metadata(config), "summary": summary})
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
