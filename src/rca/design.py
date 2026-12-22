"""The main study's design file (configs/main_design.toml) and its three tests.

AI-written (Claude Code, 22 Dec 2026), disclosed in the AI-use log. The file holds
the choices; this module fixes what each one means, before the main runs.
"""

import tomllib
from pathlib import Path

import numpy as np

from rca.conditions import ALL_CONDITIONS, Config
from rca.labels import SYNTAX
from rca.stats import cluster_bootstrap, em, holm, sign_flip_test, target_bits

REQUIRED = {
    "": ("status",),
    "tasks": ("exclude_samples", "n_tasks", "n_repositories"),
    "prompts": ("conditions", "format"),
    "models": ("general", "code"),
    "H1": ("from", "to"), "H2": ("from", "to"), "H3": ("from", "to"),
    "unused": ("start_bits", "drop_bits", "sensitivity_drop_bits"),
    "test": ("alpha", "n_boot", "n_flips", "seed"),
}


def load_design(path: str | Path) -> dict:
    d = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    for section, keys in REQUIRED.items():
        missing = [k for k in keys if k not in (d if section == "" else d.get(section, {}))]
        if missing:
            raise ValueError(f"{path}: [{section or 'top level'}] is missing {missing}")
    if d["status"] not in ("draft", "final"):
        raise ValueError(f"{path}: status must be draft or final")
    conds = d["prompts"]["conditions"]
    unknown = set(conds) - set(ALL_CONDITIONS)
    if unknown:
        raise ValueError(f"{path}: unknown conditions {sorted(unknown)}")
    for h in ("H1", "H2", "H3"):
        if not {d[h]["from"], d[h]["to"]} <= set(conds):
            raise ValueError(f"{path}: [{h}] compares conditions that are not run")
    return d


def prompt_config(design: dict) -> Config:
    """The packing settings, as rca.conditions takes them."""
    fields = Config().to_dict()
    return Config(**{k: design["prompts"][k] for k in fields if k in design["prompts"]})


# ---------------------------------------------------------------- per-task outcomes

def class_bits(labels: list[dict], unmixed: bool = False, per_char: bool = False) -> dict:
    """{(task, condition): {"cross_file": mean bits, "syntax": mean bits}} from labels.jsonl rows."""
    total: dict = {}
    for r in labels:
        group = "cross_file" if r["label"] == "cross_file" else "syntax" if r["label"] in SYNTAX else None
        if group is None or (unmixed and r["mixed"]):
            continue
        cell = total.setdefault((r["task_id"], r["condition"]), {}).setdefault(group, [0.0, 0])
        cell[0] += r["bits"]
        cell[1] += r["end"] - max(r["start"], 0) if per_char else 1
    return {k: {g: b / n for g, (b, n) in v.items()} for k, v in total.items()}


def h1_values(by: dict, a: str, b: str) -> dict[str, float]:
    return {t: em(by[b][t]) - em(by[a][t]) for t in by[a].keys() & by[b].keys()}


def h2_values(bits: dict, a: str, b: str) -> dict[str, float]:
    out = {}
    for (task, cond), before in bits.items():
        after = bits.get((task, b))
        if cond != a or after is None or not {"cross_file", "syntax"} <= before.keys() & after.keys():
            continue
        out[task] = (before["cross_file"] - after["cross_file"]) - (before["syntax"] - after["syntax"])
    return out


def h3_values(general: dict, code: dict, a: str, b: str) -> dict[str, float]:
    tasks = general[a].keys() & general[b].keys() & code[a].keys() & code[b].keys()
    saved = lambda by, t: target_bits(by[a][t]) - target_bits(by[b][t])
    return {t: saved(code, t) - saved(general, t) for t in tasks}


def average(values: list[dict[str, float]]) -> dict[str, float]:
    """Mean over models of a per-task outcome, on the tasks every model has."""
    tasks = set.intersection(*(set(v) for v in values))
    return {t: float(np.mean([v[t] for v in values])) for t in tasks}


def unused(by: dict, cond: str, start_bits: float, drop_bits: float, need_definition: bool = True) -> dict:
    """Tasks whose block holds the definition and whose name starts at `start_bits` or more,
    but gets less than `drop_bits` cheaper. `need_definition=False` gives the same share
    for a condition that never holds it (random), as the reference."""
    held = [t for t, r in by[cond].items() if (r["relevant_packed"] or not need_definition) and t in by["none"]
            and target_bits(by["none"][t]) >= start_bits]
    n = sum(target_bits(by["none"][t]) - target_bits(by[cond][t]) < drop_bits for t in held)
    return {"eligible": len(held), "unused": n, "share": n / len(held) if held else None}


def unused_table(design: dict, by: dict) -> dict:
    """{drop_bits: {condition: share}} at the design's cut-off and its sensitivity values."""
    u = design["unused"]
    return {str(drop): {c: unused(by, c, u["start_bits"], drop, need_definition=c != "random")
                        for c in ("random", "bm25", "bm25_graph", "oracle") if c in by}
            for drop in (u["drop_bits"], *u["sensitivity_drop_bits"])}


# ---------------------------------------------------------------- the tests

def run_tests(design: dict, general: dict, code: dict, labels: dict[str, list[dict]] | None,
              tasks: set[str] | None = None) -> dict:
    """H1 to H3 as the design states them. `general` and `code` are
    rca.stats.by_condition rows; `labels` maps "general" and "code" to labels.jsonl
    rows. A hypothesis whose conditions are missing from the runs is None and
    leaves the Holm family; the main runs hold them all."""
    t = design["test"]
    repo = {k: r["repo_id"] for by in (general, code) for cell in by.values() for k, r in cell.items()}
    ends = {h: (design[h]["from"], design[h]["to"]) for h in ("H1", "H2", "H3")}
    have = lambda h: all(c in by for by in (general, code) for c in ends[h])
    values = {
        "H1": average([h1_values(by, *ends["H1"]) for by in (general, code)]) if have("H1") else None,
        "H2": (average([h2_values(class_bits(labels[m]), *ends["H2"]) for m in ("general", "code")])
               if have("H2") and labels else None),
        "H3": h3_values(general, code, *ends["H3"]) if have("H3") else None,
    }
    out = {}
    for h, v in values.items():
        keep = sorted(k for k in v if tasks is None or k in tasks) if v else []
        if not keep:
            out[h] = None
            continue
        x, c = [v[k] for k in keep], [repo[k] for k in keep]
        out[h] = {"outcome": design[h].get("outcome"), "from": ends[h][0], "to": ends[h][1],
                  **cluster_bootstrap(x, c, t["n_boot"], t["seed"]).to_dict(),
                  "p": sign_flip_test(x, c, t["n_flips"], t["seed"])}
    adjusted = holm({h: r["p"] for h, r in out.items() if r})
    for h, p in adjusted.items():
        out[h]["p_holm"], out[h]["significant"] = p, p < t["alpha"]
    return out
