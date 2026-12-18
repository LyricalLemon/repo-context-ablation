"""Apply the pilot gates (configs/pilot_gates.toml) to a run, and save the verdicts.

AI-written (Claude Code, 9 Dec 2026; format checks and the oracle-position
report added 18 Dec 2026), disclosed in the AI-use log.
See rca.gates for what each margin means.

Usage (lab machine, inside the rca environment; CPU only, reads results):
    python scripts/check_gates.py RUN_DIR                     # gates 1 and 2 for the run's model
    python scripts/check_gates.py RUN_DIR --native NATIVE_DIR # also gate 3 (Qwen: plain run, native run)
    python scripts/check_gates.py MVP_RUN_DIR --dev           # development data only, never a pilot result

Output: gates.json in RUN_DIR (gates_dev.json with --dev), holding the verdicts,
the margins file's sha256 and the git commit. A run built from the MVP
prompts is refused without --dev, so the MVP cannot be reported as the pilot.
The main run must be in the plain format and the --native run in the native
format. If the run's summary has the oracle-position control, it is copied into
gates.json and printed, labelled report-only: no decision depends on it.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from rca.gates import check_run_formats, gate_format, gate_no_context, gate_oracle, load_gates
from rca.runlog import REPO_ROOT, git_state, write_json


def load_run(run: Path) -> tuple[dict, list[dict]]:
    meta = json.loads((run / "meta.json").read_text())
    rows = [json.loads(x) for x in (run / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    return meta, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run folder (plain format)")
    ap.add_argument("--native", help="run folder with the native format, for gate 3")
    ap.add_argument("--gates", default=str(REPO_ROOT / "configs" / "pilot_gates.toml"))
    ap.add_argument("--dev", action="store_true", help="development data (e.g. the MVP): label it so")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = load_gates(args.gates)
    meta, rows = load_run(run)
    prompts = meta["config"].get("prompts", "")
    if "mvp_prompts" in Path(prompts).name and not args.dev:
        print(f"{run.name} was built from the MVP prompts ({Path(prompts).name}); "
              "pass --dev to check it as development data", file=sys.stderr)
        return 1

    try:
        native_meta, native_rows = load_run(Path(args.native)) if args.native else (None, None)
        check_run_formats(meta, native_meta)
        verdicts = {"oracle": gate_oracle(rows, cfg), "no_context": gate_no_context(rows, cfg)}
        if args.native:
            verdicts["format"] = gate_format(rows, native_rows, cfg)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    summary_path = run / "summary.json"
    position = json.loads(summary_path.read_text()).get("oracle_position") if summary_path.exists() else None

    out = {
        "status": "development data, not a pilot result" if args.dev else "pilot",
        "run": str(run),
        "native_run": args.native,
        "model": meta["config"]["model"],
        "gates_file": args.gates,
        "gates_sha256": hashlib.sha256(Path(args.gates).read_bytes()).hexdigest(),
        "git": git_state(),
        "verdicts": verdicts,
        "report_only": {"oracle_position": position},
    }
    path = run / ("gates_dev.json" if args.dev else "gates.json")
    write_json(path, out)

    o, z = verdicts["oracle"], verdicts["no_context"]
    print(f"{out['status'].upper()} | {out['model']} | {o['n']} tasks")
    print(f"Gate 1, oracle beats none: {'PASS' if o['passed'] else 'FAIL'}")
    print(f"  EM {o['em_none']} -> {o['em_oracle']} (+{o['em_gain_pct']} points; needs {o['min_em_gain_pct']}) "
          f"{'ok' if o['em_passed'] else 'short'}")
    print(f"  '.name' bits lower on {o['tasks_lower']}/{o['n']} ({o['tasks_lower_pct']}%; "
          f"needs {o['min_tasks_lower_pct']}%) {'ok' if o['bits_passed'] else 'short'}")
    print(f"Gate 2, no context above zero: {'PASS' if z['passed'] else 'FAIL'}")
    print(f"  EM {z['em']}/{z['n']} ({z['em_pct']}%; needs {z['min_em_pct']}%) from the {z['cursor']} cursor; "
          f"benchmark cursor {z['em_standard_reported']}/{z['n']} (reported only)")
    if "format" in verdicts:
        f = verdicts["format"]
        print(f"Gate 3, format: use {f['decision'].upper()}")
        for cond, p in f["conditions"].items():
            print(f"  {cond}: plain {p['em_plain']}, native {p['em_native']} "
                  f"({p['em_gain_tasks']:+d} tasks; needs {f['min_em_gain_pct']}%) {'ok' if p['passed'] else 'short'}")
    if position:
        print(f"Oracle position (report-only, no gate): n {position['n']}; '.name' bits first "
              f"{position['first_target_bits_mean']:.2f} / last {position['last_target_bits_mean']:.2f} "
              f"(first higher on {position['tasks_first_higher']}); EM first {position['em_first']} / "
              f"last {position['em_last']}")
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
