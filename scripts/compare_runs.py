"""Compare two runs row by row: same greedy line, same exact match, how far the bits moved.

AI-written (Claude Code, 22 Dec 2026), disclosed in the AI-use log.

Used to accept a change to the runner: rerun prompts that already have a run of
record and compare. Rows are paired by task and condition. If the runs used
different prompt files, only rows whose context and completion are identical in both
are compared, so a new file may add conditions to old ones.

Usage (lab machine, CPU only):
    python scripts/compare_runs.py $FYP/runs/pilot/<old run> $FYP/runs/pilot/<new run>

Exit code 0 if every shared row has the same first line and the same exact match, 1 otherwise.
"""

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path


def load(run: Path) -> dict[tuple[str, str], dict]:
    rows = [json.loads(x) for x in (run / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    return {(r["task_id"], r["condition"]): r for r in rows}


def prompt_texts(config: dict) -> dict[tuple[str, str], tuple[str, str]]:
    """What each row showed the model, from the run's prompt file (which must be unchanged)."""
    data = Path(config["prompts"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != config["prompts_sha256"]:
        raise ValueError(f"{config['prompts']} has changed since the run")
    rows = map(json.loads, data.decode("utf-8").splitlines())
    return {(r["task_id"], r["condition"]): (r["context"], r["completion"]) for r in rows}


def compare(old: dict, new: dict) -> dict:
    shared = sorted(old.keys() & new.keys())
    if not shared:
        raise ValueError("the runs share no rows")
    diffs = {k: abs(old[k]["target_bits"]["bits"] - new[k]["target_bits"]["bits"]) for k in shared}
    lines = {k: abs(old[k]["line_bits"] - new[k]["line_bits"]) for k in shared}
    seconds = lambda run: statistics.mean(run[k]["seconds_score"] + run[k]["seconds_generate"] for k in shared)
    worst = max(shared, key=diffs.get)
    return {
        "shared_rows": len(shared),
        "only_old": len(old.keys() - new.keys()),
        "only_new": len(new.keys() - old.keys()),
        "different_line": [list(k) for k in shared if old[k]["generated"] != new[k]["generated"]],
        "different_em": [list(k) for k in shared if old[k]["em"] != new[k]["em"]],
        "target_bits_max_abs_diff": diffs[worst],
        "target_bits_max_at": list(worst),
        "target_bits_mean_diff": statistics.mean(new[k]["target_bits"]["bits"] - old[k]["target_bits"]["bits"]
                                                 for k in shared),
        "line_bits_max_abs_diff": max(lines.values()),
        "seconds_per_row": [round(seconds(old), 2), round(seconds(new), 2)],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    args = ap.parse_args()
    cfgs = [json.loads((r / "meta.json").read_text())["config"] for r in (args.old, args.new)]
    if cfgs[0]["model"] != cfgs[1]["model"]:
        print(f"the runs used different models: {cfgs[0]['model']} and {cfgs[1]['model']}", file=sys.stderr)
        return 1
    old, new = load(args.old), load(args.new)
    if cfgs[0]["prompts_sha256"] != cfgs[1]["prompts_sha256"]:
        a, b = prompt_texts(cfgs[0]), prompt_texts(cfgs[1])
        same = {k for k in a.keys() & b.keys() if a[k] == b[k]}
        print(f"different prompt files: comparing the {len(same)} rows with identical text")
        old, new = ({k: r for k, r in run.items() if k in same} for run in (old, new))
    out = compare(old, new)
    print(json.dumps(out, indent=2))
    same = not out["different_line"] and not out["different_em"]
    print("SAME lines and exact matches" if same else "DIFFERENT lines or exact matches")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
