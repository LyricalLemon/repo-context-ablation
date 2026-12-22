"""Pilot gates: apply the margins in configs/pilot_gates.toml to a run's results.

AI-written (Claude Code, 9 Dec 2026), disclosed in the AI-use log. The margins
are Noah Dias's (9 Dec 2026); this module fixes exactly what each one means.

Rows are run_mvp.py result rows (rca.mvp.run_row). Every comparison is made in
whole numbers, count * 100 >= pct * n, so a result exactly on a margin passes
and floating-point rounding cannot decide a gate. A gate refuses to judge if its
task sets do not pair up, or if the number of tasks is not the configured one.
"""

import tomllib
from pathlib import Path

REQUIRED = {
    "": ("n_tasks",),
    "oracle": ("min_em_gain_pct", "min_tasks_lower_pct"),
    "no_context": ("min_em_pct", "cursor"),
    "format": ("min_em_gain_pct", "conditions"),
}


def load_gates(path: str | Path) -> dict:
    cfg = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    for section, keys in REQUIRED.items():
        table = cfg if section == "" else cfg.get(section, {})
        missing = [k for k in keys if k not in table]
        if missing:
            raise ValueError(f"{path}: [{section or 'top level'}] is missing {missing}")
    if cfg["no_context"]["cursor"] != "backed_up":
        raise ValueError("only the backed-up cursor is supported for gate 2")
    return cfg


def at_least(count: int, n: int, pct: int) -> bool:
    """count / n >= pct / 100, in whole numbers."""
    return count * 100 >= pct * n


def _by_task(rows: list[dict], condition: str) -> dict[str, dict]:
    out = {}
    for r in rows:
        if r["condition"] != condition:
            continue
        if r["task_id"] in out:
            raise ValueError(f"two {condition} rows for {r['task_id']}")
        out[r["task_id"]] = r
    return out


def _paired(a: dict, b: dict, what: str, cfg: dict) -> int:
    if a.keys() != b.keys():
        raise ValueError(f"{what}: the task sets differ ({len(a.keys() ^ b.keys())} unpaired tasks)")
    n = len(a)
    if n != cfg["n_tasks"]:
        raise ValueError(f"{what}: {n} tasks, but the gates are set for {cfg['n_tasks']}")
    return n


def gate_oracle(rows: list[dict], cfg: dict) -> dict:
    """Gate 1: oracle EM minus none EM, and how often the oracle lowers the '.name' bits."""
    none, oracle = _by_task(rows, "none"), _by_task(rows, "oracle")
    n = _paired(none, oracle, "gate 1", cfg)
    em_none = sum(r["em"] for r in none.values())
    em_oracle = sum(r["em"] for r in oracle.values())
    lower = sum(oracle[t]["target_bits"]["bits"] < none[t]["target_bits"]["bits"] for t in none)
    m = cfg["oracle"]
    em_ok = at_least(em_oracle - em_none, n, m["min_em_gain_pct"])
    bits_ok = at_least(lower, n, m["min_tasks_lower_pct"])
    return {
        "gate": "oracle beats no context",
        "n": n,
        "em_none": em_none,
        "em_oracle": em_oracle,
        "em_gain_tasks": em_oracle - em_none,
        "em_gain_pct": round(100 * (em_oracle - em_none) / n, 1),
        "min_em_gain_pct": m["min_em_gain_pct"],
        "em_passed": em_ok,
        "tasks_lower": lower,
        "tasks_lower_pct": round(100 * lower / n, 1),
        "min_tasks_lower_pct": m["min_tasks_lower_pct"],
        "bits_passed": bits_ok,
        "passed": em_ok and bits_ok,
    }


def gate_no_context(rows: list[dict], cfg: dict) -> dict:
    """Gate 2: no-context EM from the backed-up cursor; the benchmark-cursor EM is reported only."""
    none = _by_task(rows, "none")
    n = _paired(none, none, "gate 2", cfg)
    em = sum(r["em"] for r in none.values())
    standard = [r["em_standard"] for r in none.values()]
    em_standard = None if None in standard else sum(standard)  # None: not generated in this run
    m = cfg["no_context"]
    return {
        "gate": "no-context score above zero",
        "n": n,
        "cursor": m["cursor"],
        "em": em,
        "em_pct": round(100 * em / n, 1),
        "min_em_pct": m["min_em_pct"],
        "em_standard_reported": em_standard,
        "passed": at_least(em, n, m["min_em_pct"]),
    }


def check_run_formats(plain_meta: dict, native_meta: dict | None = None) -> None:
    """The main run must use the plain format and the --native run the native one
    (added 18 Dec 2026, also AI-written). Runs from before the pilot recorded
    "plain" in their config, so they pass as plain."""
    fmt = plain_meta["config"].get("prompt_format", "plain")
    if fmt != "plain":
        raise ValueError(f"the main run uses the {fmt} format; gates 1 and 2 are judged on the plain format")
    if native_meta is not None:
        nfmt = native_meta["config"].get("prompt_format", "plain")
        if nfmt != "native":
            raise ValueError(f"the --native run uses the {nfmt} format, not native")
        if native_meta["config"]["model"] != plain_meta["config"]["model"]:
            raise ValueError("the plain and native runs use different models")


def gate_format(plain_rows: list[dict], native_rows: list[dict], cfg: dict) -> dict:
    """Gate 3 (Qwen): native format only if it beats plain by the margin in every listed condition."""
    m = cfg["format"]
    per = {}
    for cond in m["conditions"]:
        plain, native = _by_task(plain_rows, cond), _by_task(native_rows, cond)
        n = _paired(plain, native, f"gate 3 ({cond})", cfg)
        em_plain = sum(r["em"] for r in plain.values())
        em_native = sum(r["em"] for r in native.values())
        per[cond] = {
            "n": n,
            "em_plain": em_plain,
            "em_native": em_native,
            "em_gain_tasks": em_native - em_plain,
            "passed": at_least(em_native - em_plain, n, m["min_em_gain_pct"]),
        }
    use_native = all(p["passed"] for p in per.values())
    return {
        "gate": "native format beats plain",
        "min_em_gain_pct": m["min_em_gain_pct"],
        "conditions": per,
        "decision": "native" if use_native else "plain",
    }
