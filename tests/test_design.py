"""Tests for the main study's design file, task set and pre-registered tests.

AI-written (Claude Code, 22 Dec 2026), disclosed in the AI-use log. CPU only.
"""

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

from rca.conditions import Config
from rca.design import average, class_bits, h2_values, load_design, prompt_config, run_tests, unused, unused_table
from rca.stats import sign_flip_test

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "configs" / "main_design.toml"


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_design_file_loads_and_matches_the_code_defaults():
    d = load_design(DESIGN)
    assert prompt_config(d) == Config()  # build_prompts.py's defaults are the design's settings
    assert d["prompts"]["format"] == "plain" and set(d["models"].values()) == {"qwen", "qwen_base"}


@pytest.mark.parametrize("old, new, message", [
    ('status = "draft"', 'status = "maybe"', "draft or final"),
    ('to = "bm25_graph"', 'to = "oracle_last"', "not run"),
    ('"usage", "oracle"]', '"usages", "oracle"]', "unknown conditions"),
    ("start_bits = 2.0", "", "missing"),
])
def test_a_broken_design_is_refused(tmp_path, old, new, message):
    text = DESIGN.read_text(encoding="utf-8").replace('status = "final"', 'status = "draft"')
    assert old in text
    (tmp_path / "d.toml").write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_design(tmp_path / "d.toml")


def test_main_set():
    row = lambda t, r, status="unique": {"task_id": t, "repo_id": r, "status": status}
    defs = [row("t5", "b"), row("t1", "a"), row("t2", "a"), row("t3", "b", "not_found"), row("t4", "c")]
    straddles = [{"task_id": "t4", "qwen": True, "gemma": False}, {"task_id": "t5", "qwen": False, "gemma": False}]
    got = script("make_main_set").main_set(defs, straddles, [row("t1", "a")])
    assert [(r["task_id"], r["new_repository"]) for r in got] == [("t2", False), ("t5", True)]


# --- the sign-flip test ----------------------------------------------------------

def test_sign_flip_matches_every_arrangement():
    x, c = [3.0, 1.0, 2.0, -0.5, 4.0, 1.5], ["a", "a", "b", "c", "d", "e"]
    sums = np.array([4.0, 2.0, -0.5, 4.0, 1.5])
    exact = np.mean([abs(np.dot(s, sums)) >= sums.sum() - 1e-9 for s in itertools.product((-1, 1), repeat=5)])
    assert sign_flip_test(x, c, 50_000) == pytest.approx(exact, abs=0.01)


def test_sign_flip_keeps_its_level_when_tasks_repeat_within_repositories():
    rng, hits = np.random.default_rng(0), 0
    c = np.repeat(np.arange(30), 6)
    for i in range(300):
        hits += sign_flip_test(np.repeat(rng.normal(0, 1, 30), 6), c, 400, seed=i) < 0.05
    assert hits / 300 < 0.09  # treating the 180 tasks as independent gives over 0.4


# --- the three hypotheses on made-up runs --------------------------------------------

def test_class_bits_and_h2_by_hand():
    tok = lambda cond, label, bits, mixed=False, start=0, end=1: {
        "task_id": "t", "condition": cond, "label": label, "bits": bits, "mixed": mixed, "start": start, "end": end}
    rows = [tok("none", "cross_file", 6, True, 0, 4), tok("none", "cross_file", 2, False, 4, 6),
            tok("none", "punctuation", 1), tok("none", "keyword", 3), tok("none", "local", 99),
            tok("bm25", "cross_file", 1, True, 0, 4), tok("bm25", "cross_file", 1, False, 4, 6),
            tok("bm25", "punctuation", 1), tok("bm25", "keyword", 2)]
    assert class_bits(rows)["t", "none"] == {"cross_file": 4, "syntax": 2}
    assert h2_values(class_bits(rows), "none", "bm25") == {"t": (4 - 1) - (2 - 1.5)}
    assert h2_values(class_bits(rows, unmixed=True), "none", "bm25") == {"t": (2 - 1) - 0.5}
    assert class_bits(rows, per_char=True)["t", "none"]["cross_file"] == 8 / 6
    assert h2_values(class_bits([r for r in rows if r["label"] != "punctuation" and r["label"] != "keyword"]),
                     "none", "bm25") == {}  # no syntax token: left out
    assert average([{"t": 1.0, "u": 5.0}, {"t": 3.0}]) == {"t": 2.0}


def cells(name_bits: dict, em: dict, n=40):
    """{condition: {task: row}}: bits and exact match per condition, two tasks per repository."""
    return {c: {f"t{i}": {"task_id": f"t{i}", "repo_id": f"r{i // 2}", "em": i < em[c], "relevant_packed": True,
                          "target_bits": {"bits": name_bits[c] + 0.01 * (i % 3)}} for i in range(n)} for c in em}


def test_run_tests_states_each_hypothesis_as_the_design_does():
    design = load_design(DESIGN)
    design["test"].update(n_boot=500, n_flips=2000)
    em = {"none": 4, "bm25": 10, "bm25_graph": 30, "oracle": 30}
    general = cells({"none": 8, "bm25": 4, "bm25_graph": 2, "oracle": 1.0}, em)
    code = cells({"none": 7, "bm25": 4, "bm25_graph": 2, "oracle": 0.5}, em)
    labels = [{"task_id": f"t{i}", "condition": c, "label": lab, "bits": b, "mixed": False, "start": 0, "end": 1}
              for i in range(40) for c, lab, b in (("none", "cross_file", 5), ("none", "punctuation", 1),
                                                   ("bm25", "cross_file", 2), ("bm25", "punctuation", 0.5))]
    out = run_tests(design, general, code, {"general": labels, "code": labels})
    assert out["H1"]["estimate"] == 50 and out["H1"]["clusters"] == 20
    assert out["H2"]["estimate"] == pytest.approx(3 - 0.5)
    assert out["H3"]["estimate"] == pytest.approx((7 - 0.5) - (8 - 1.0))  # the code model saves less here
    assert all(out[h]["p_holm"] >= out[h]["p"] and out[h]["significant"] for h in ("H1", "H2", "H3"))
    part = run_tests(design, general, code, {"general": labels, "code": labels}, tasks={"t0", "t1", "t2"})
    assert part["H1"]["n"] == 3
    general.pop("bm25_graph")
    out = run_tests(design, general, code, None)
    assert out["H1"] is None and out["H2"] is None and out["H3"]["p_holm"] == out["H3"]["p"]


def test_unused():
    by = cells({"none": 3.0, "oracle": 2.5, "random": 2.9}, {"none": 0, "oracle": 0, "random": 0}, n=4)
    assert unused(by, "oracle", 2.0, 1.0) == {"eligible": 4, "unused": 4, "share": 1.0}
    assert unused(by, "oracle", 2.0, 0.2) == {"eligible": 4, "unused": 0, "share": 0.0}
    assert unused(by, "oracle", 5.0, 1.0) == {"eligible": 0, "unused": 0, "share": None}
    for r in by["random"].values():
        r["relevant_packed"] = False
    assert unused(by, "random", 2.0, 1.0)["eligible"] == 0
    assert unused(by, "random", 2.0, 1.0, need_definition=False)["unused"] == 4
    table = unused_table(load_design(DESIGN), by)
    assert list(table) == ["1.0", "0.5", "2.0"] and table["1.0"]["random"]["eligible"] == 4


def test_the_committed_design_is_final():
    d = load_design(DESIGN)
    assert d["status"] == "final" and d["decided"] and d["decided_by"]
