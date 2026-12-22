"""Label the tokens of a finished run by syntax class, and summarise bits per class.

AI-written (Claude Code, 22 Dec 2026), disclosed in the AI-use log. See rca.labels
for the classes and the rule for tokens that mix them.

Usage (lab machine, inside the rca environment; CPU only, no model):
    python scripts/label_tokens.py $FYP/runs/pilot/<run folder>
    python scripts/label_tokens.py --hand-sheet pilot_sample     # a sheet of true lines to label by hand
    python scripts/label_tokens.py --score-sheet pilot_sample    # compare the filled sheet with the labels

Output, in the run folder:
    labels.jsonl          one row per token of tokens.jsonl, in the same order, with its class
    labels_summary.json   bits by class and condition, with and without mixed tokens, and per character

The sheet goes to $FYP/data/cceval/<sample>_hand_labels.csv, without the labels, so
it can be filled in before seeing them. Punctuation is left out of it: its label
follows from the character. The sheet never overwrites one that exists.
"""

import argparse
import collections
import csv
import json
import os
import sys
from pathlib import Path

from rca.data.cceval import load_tasks, nth_line_offset
from rca.graph import RepoGraph
from rca.labels import CLASSES, SYNTAX, NameClassifier, Piece, label_completion, label_token
from rca.repo import read_py_files
from rca.runlog import git_state, write_json
from rca.symbols import task_target

FYP = Path(os.environ.get("FYP", "/vol/research/Noah_Dias_FYP"))
CCEVAL = FYP / "data" / "cceval"


def label_tasks(task_ids: list[str]) -> dict[str, list[Piece]]:
    tasks = {t.task_id: t for t in load_tasks(FYP / "benchmarks" / "cceval" / "python" / "line_completion.jsonl")}
    out = {}
    for tid in task_ids:
        t = tasks[tid]
        files = read_py_files(CCEVAL / "repos" / t.repo_id).files
        source = files[t.file]
        start = nth_line_offset(source, t.context_start_lineno) + len(t.prompt) - 1  # the dot
        graph = RepoGraph({p: s for p, s in files.items() if p != t.file})
        out[tid] = label_completion(NameClassifier(graph, t.file, source), source, start,
                                    "." + t.groundtruth + "\n", task_target(t.groundtruth))
    return out


def summarise(rows: list[dict]) -> dict:
    """Per condition and class: tokens, characters, total bits, and bits per token and per character."""
    out = {}
    for cond in dict.fromkeys(r["condition"] for r in rows):
        out[cond] = {}
        for key, keep in (("all", lambda r: True), ("unmixed", lambda r: not r["mixed"])):
            table = {}
            for name, members in [(c, (c,)) for c in CLASSES] + [("syntax", SYNTAX)]:
                got = [r for r in rows if r["condition"] == cond and r["label"] in members and keep(r)]
                if got:
                    bits, chars = sum(r["bits"] for r in got), sum(r["end"] - max(r["start"], 0) for r in got)
                    table[name] = {"tokens": len(got), "chars": chars, "bits": round(bits, 3),
                                   "bits_per_token": round(bits / len(got), 4), "bits_per_char": round(bits / chars, 4)}
            out[cond][key] = table
    return out


def label_run(run: Path) -> int:
    tokens = [json.loads(x) for x in (run / "tokens.jsonl").read_text(encoding="utf-8").splitlines()]
    pieces = label_tasks(list(dict.fromkeys(t["task_id"] for t in tokens)))
    rows = []
    for t in tokens:
        label, mixed = label_token(pieces[t["task_id"]], t["start"], t["end"])
        rows.append({k: t[k] for k in ("task_id", "condition", "start", "end", "text", "bits")}
                    | {"label": label, "mixed": mixed})
    (run / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary = summarise(rows)
    write_json(run / "labels_summary.json", {"git": git_state(), "summary": summary})
    conds = list(summary)
    print(f"{'bits per token':<14}{'tokens':>7}" + "".join(f"{c:>13}" for c in conds))
    for name in CLASSES + ("syntax",):
        if name in summary[conds[0]]["all"]:
            print(f"{name:<14}{summary[conds[0]]['all'][name]['tokens']:>7}" + "".join(
                f"{summary[c]['all'][name]['bits_per_token']:>13.3f}" for c in conds))
    print(f"mixed tokens: {sum(r['mixed'] for r in rows if r['condition'] == conds[0])} of "
          f"{sum(r['condition'] == conds[0] for r in rows)}")
    print(f"saved {run / 'labels.jsonl'}")
    return 0


def sheet_rows(sample: str) -> list[tuple[str, str, Piece]]:
    ids = [json.loads(x)["task_id"] for x in (CCEVAL / f"{sample}.jsonl").read_text(encoding="utf-8").splitlines()]
    pieces = label_tasks(ids)
    return [(tid, "".join(p.text for p in pieces[tid]), p) for tid in ids for p in pieces[tid]
            if p.label != "punctuation" and p.why != "the task's target"]


def hand_sheet(sample: str) -> int:
    path = CCEVAL / f"{sample}_hand_labels.csv"
    if path.exists():
        print(f"{path} exists; move it away to make a new one", file=sys.stderr)
        return 1
    tasks = {t.task_id: t for t in load_tasks(FYP / "benchmarks" / "cceval" / "python" / "line_completion.jsonl")}
    rows = sheet_rows(sample)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["task_id", "file", "line", "true_line", "offset", "piece", "your_label"])
        for tid, _, p in rows:
            t = tasks[tid]
            line = t.context_start_lineno + t.prompt.count("\n") + 1
            shown = t.prompt.split("\n")[-1].lstrip() + t.groundtruth
            w.writerow([tid, f"{t.repo_id}/{t.file}", line, shown, p.start, p.text, ""])
    print(f"{len(rows)} pieces from {len({r[0] for r in rows})} lines -> {path}")
    print("labels: " + ", ".join(c for c in CLASSES if c not in ("punctuation", "layout")))
    return 0


def score_sheet(sample: str) -> int:
    path = CCEVAL / f"{sample}_hand_labels.csv"
    with open(path, newline="", encoding="utf-8-sig") as fh:
        hand = {(r["task_id"], int(r["offset"])): r["your_label"].strip().lower() for r in csv.DictReader(fh)}
    pairs, bad = collections.Counter(), 0
    for tid, _, p in sheet_rows(sample):
        mine = hand.get((tid, p.start), "")
        if mine and mine not in CLASSES:
            print(f"{tid} {p.text!r}: {mine!r} is not a class", file=sys.stderr)
            bad += 1
        elif mine:
            pairs[mine, p.label] += 1
            if mine != p.label:
                print(f"{tid} {p.text!r}: by hand {mine}, by code {p.label} ({p.why})")
    n = sum(pairs.values())
    print(f"{sum(v for (a, b), v in pairs.items() if a == b)} of {n} filled pieces agree; "
          f"{len(hand) - n - bad} blank, {bad} not a class")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("run", nargs="?", type=Path)
    what.add_argument("--hand-sheet", metavar="SAMPLE")
    what.add_argument("--score-sheet", metavar="SAMPLE")
    args = ap.parse_args()
    if args.hand_sheet:
        return hand_sheet(args.hand_sheet)
    return score_sheet(args.score_sheet) if args.score_sheet else label_run(args.run)


if __name__ == "__main__":
    sys.exit(main())
