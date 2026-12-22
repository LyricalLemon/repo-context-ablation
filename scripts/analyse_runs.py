"""Paired effects with intervals for one or two finished runs.

AI-written (Claude Code, 22 Dec 2026), disclosed in the AI-use log. See rca.stats.

Usage (lab machine, CPU only):
    python scripts/analyse_runs.py $FYP/runs/pilot/<run>                # conditions against none, and the contrasts
    python scripts/analyse_runs.py <general run> <code run>             # also model by context (H3)
    python scripts/analyse_runs.py <run> --out analysis.json

p-values are exact sign tests, not corrected for multiple comparisons. The main
study's corrected tests follow configs/main_design.toml.
"""

import argparse
import json
import sys
from pathlib import Path

from rca.runlog import git_state, write_json
from rca.stats import by_condition, interaction, paired, regress

# (from, to): what `to` adds over `from`
CONTRASTS = [("bm25", "bm25_graph"), ("usage", "oracle"), ("bm25", "oracle"), ("oracle_first", "oracle_last")]


def load(run: Path) -> tuple[str, dict]:
    meta = json.loads((run / "meta.json").read_text())
    rows = [json.loads(x) for x in (run / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    return meta["config"]["model"], by_condition(rows)


def show(label: str, p: dict) -> None:
    e, b = p["em_points"], p["bits_saved"]
    print(f"  {label:<26} n {e['n']:>4}  EM {e['estimate']:+6.1f} [{e['low']:+.1f}, {e['high']:+.1f}] "
          f"(+{p['em_gained']} -{p['em_lost']}, p {p['em_p']:.2g})  "
          f"bits saved {b['estimate']:+.2f} [{b['low']:+.2f}, {b['high']:+.2f}] "
          f"median {p['bits_saved_median']:+.2f} (p {p['bits_p']:.2g})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if len(args.runs) > 2:
        ap.error("one or two runs")

    out = {"git": git_state(), "runs": [str(r) for r in args.runs], "boot": args.boot, "seed": args.seed, "models": {}}
    loaded = [load(r) for r in args.runs]
    for model, by in loaded:
        print(f"\n{model}")
        pairs = [("none", c) for c in by if c != "none" and "none" in by]
        pairs += [(a, b) for a, b in CONTRASTS if a in by and b in by]
        res = out["models"][model] = {}
        for a, b in pairs:
            res[f"{a} -> {b}"] = paired(by[a], by[b], args.boot, args.seed)
            show(f"{a} -> {b}", res[f"{a} -> {b}"])

    if len(loaded) == 2:
        (m0, a), (m1, b) = loaded
        if m0 == m1:
            print("both runs used the same model; no model by context effect", file=sys.stderr)
            return 1
        print(f"\nExtra gain of {m1} over {m0} from each context (model by context)")
        out["interaction"] = {}
        for c in a:
            if c == "none" or c not in b:
                continue
            i = interaction((a["none"], a[c]), (b["none"], b[c]), args.boot, args.seed)
            long = [{"repo_id": r["repo_id"], "model": k, "context": int(cond == c), "em": r["em"],
                     "bits": r["target_bits"]["bits"]}
                    for k, by in enumerate((a, b)) for cond in ("none", c) for r in by[cond].values()
                    if r["task_id"] in a[c] and r["task_id"] in b[c]]
            i["logistic_em"], i["linear_bits"] = regress(long, "em"), regress(long, "bits")
            out["interaction"][c] = i
            e, s, g = i["em_points"], i["bits_saved"], i["logistic_em"]["model_x_context"]
            print(f"  {c:<12} EM {e['estimate']:+6.1f} [{e['low']:+.1f}, {e['high']:+.1f}]  bits saved "
                  f"{s['estimate']:+.2f} [{s['low']:+.2f}, {s['high']:+.2f}]  log odds {g['coef']:+.2f} (p {g['p']:.2g})")
    if args.out:
        write_json(args.out, out)
        print(f"\nsaved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
