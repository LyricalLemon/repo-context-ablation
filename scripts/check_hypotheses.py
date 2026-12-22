"""Test H1 to H3 as configs/main_design.toml states them, with Holm correction.

AI-written (Claude Code, 22 Dec 2026), disclosed in the AI-use log. See rca.design.
Written and committed before the main runs, so the analysis is fixed in advance.

Both runs need labels first: python scripts/label_tokens.py <run>

Usage (lab machine, CPU only):
    python scripts/check_hypotheses.py --general <qwen_base run> --code <qwen run>
    python scripts/check_hypotheses.py ... --dev     # MVP or pilot runs: development data, not a result

Output: hypotheses.json (hypotheses_dev.json with --dev) in the code model's run folder.
"""

import argparse
import json
import sys
from pathlib import Path

from rca.design import average, class_bits, h2_values, load_design, run_tests, unused_table
from rca.runlog import committed_file, git_state, write_json
from rca.stats import by_condition, cluster_bootstrap

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--general", type=Path, required=True)
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--design", type=Path, default=ROOT / "configs" / "main_design.toml")
    ap.add_argument("--dev", action="store_true", help="allow runs other than the main study's")
    args = ap.parse_args()

    design, state = load_design(args.design), committed_file(args.design)
    runs = {"general": args.general, "code": args.code}
    configs = {m: json.loads((p / "meta.json").read_text())["config"] for m, p in runs.items()}
    for m, cfg in configs.items():
        if cfg["model"] != design["models"][m]:
            print(f"--{m} is a run of {cfg['model']}, not {design['models'][m]}", file=sys.stderr)
            return 1
    if configs["general"]["prompts_sha256"] != configs["code"]["prompts_sha256"]:
        print("the two runs used different prompt files", file=sys.stderr)
        return 1
    if not args.dev:
        if any(c.get("experiment") != "main" for c in configs.values()):
            print("not runs of the main study; pass --dev for development data", file=sys.stderr)
            return 1
        if design["status"] != "final" or not state["committed"]:
            print("the design is not final and committed", file=sys.stderr)
            return 1
    missing = [str(p) for p in runs.values() if not (p / "labels.jsonl").exists()]
    if missing:
        print(f"run scripts/label_tokens.py first on {missing}", file=sys.stderr)
        return 1

    rows = {m: by_condition(read(p / "results.jsonl")) for m, p in runs.items()}
    labels = {m: read(p / "labels.jsonl") for m, p in runs.items()}
    t = design["test"]
    out = {"status": "dev" if args.dev else "main", "git": git_state(), "design": state,
           "runs": {m: str(p) for m, p in runs.items()},
           "primary": run_tests(design, rows["general"], rows["code"], labels)}

    new = None
    if design["tasks"].get("report_new_repositories") and not args.dev:
        prompts = Path(configs["code"]["prompts"]).with_name("main_sample.jsonl")
        new = {r["task_id"] for r in read(prompts) if r["new_repository"]}
        out["new_repositories_only"] = run_tests(design, rows["general"], rows["code"], labels, new)

    repo = {k: r["repo_id"] for cell in rows["code"].values() for k, r in cell.items()}
    out["H2_sensitivity"] = {}
    for name, kw in (("unmixed", {"unmixed": True}), ("per_char", {"per_char": True})):
        v = average([h2_values(class_bits(labels[m], **kw), design["H2"]["from"], design["H2"]["to"]) for m in runs])
        keep = sorted(v)
        if keep:
            out["H2_sensitivity"][name] = cluster_bootstrap([v[k] for k in keep], [repo[k] for k in keep],
                                                            t["n_boot"], t["seed"]).to_dict()
    out["retrieved_but_unused"] = {m: unused_table(design, rows[m]) for m in runs}

    path = args.code / ("hypotheses_dev.json" if args.dev else "hypotheses.json")
    write_json(path, out)
    print("DEVELOPMENT DATA, not a result" if args.dev else "MAIN STUDY")
    for title in ("primary", "new_repositories_only"):
        if title in out:
            print(f"\n{title}")
            for h, r in out[title].items():
                print(f"  {h}: " + ("not testable on these runs" if r is None else
                      f"{r['from']} -> {r['to']}, {r['outcome']}: {r['estimate']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}], "
                      f"n {r['n']} in {r['clusters']} repositories, p {r['p']:.2g}, Holm {r['p_holm']:.2g}"))
    for name, r in out["H2_sensitivity"].items():
        print(f"  H2 {name}: {r['estimate']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}], n {r['n']}")
    print(f"\nretrieved but unused (name starts at {design['unused']['start_bits']}+ bits; random is the reference)")
    for m, table in out["retrieved_but_unused"].items():
        for drop, cs in table.items():
            print(f"  {m:<8} falls by less than {drop}: "
                  + ", ".join(f"{c} {u['unused']}/{u['eligible']}" for c, u in cs.items()))
    print(f"\nsaved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
