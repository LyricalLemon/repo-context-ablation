"""Tests for the pilot gates: each margin, exactly on it and one task short.

AI-written (Claude Code, 9 Dec 2026), disclosed in the AI-use log.

The tests read the committed configs/pilot_gates.toml, so they also pin the
margins: changing a margin makes them fail, which is intended once the pilot
has started.
"""

import pytest

from rca.gates import at_least, gate_format, gate_no_context, gate_oracle, load_gates
from rca.runlog import REPO_ROOT

GATES = REPO_ROOT / "configs" / "pilot_gates.toml"
N = 50


@pytest.fixture(scope="module")
def cfg():
    return load_gates(GATES)


def rows_for(condition: str, em_count: int, bits: list[float] | None = None, *, n: int = N,
             em_standard: int = 0) -> list[dict]:
    """n rows for one condition: the first em_count are exact matches."""
    bits = bits or [5.0] * n
    return [{"task_id": f"t{i}", "condition": condition, "em": i < em_count,
             "em_standard": i < em_standard, "target_bits": {"bits": bits[i], "exact": True}}
            for i in range(n)]


def test_margins_file_holds_the_decided_values(cfg):
    assert cfg["n_tasks"] == 50
    assert (cfg["oracle"]["min_em_gain_pct"], cfg["oracle"]["min_tasks_lower_pct"]) == (10, 70)
    assert (cfg["no_context"]["min_em_pct"], cfg["no_context"]["cursor"]) == (6, "backed_up")
    assert (cfg["format"]["min_em_gain_pct"], cfg["format"]["conditions"]) == (6, ["bm25", "oracle"])
    assert cfg["sample"] == {"exclude_sample": "mvp_sample", "seed": 1}
    assert cfg["oracle_position"]["report_only"] is True


def test_at_least_is_exact_on_the_boundary():
    assert at_least(5, 50, 10) and not at_least(4, 50, 10)
    assert at_least(35, 50, 70) and not at_least(34, 50, 70)
    assert at_least(3, 50, 6) and not at_least(2, 50, 6)
    assert not at_least(-1, 50, 0) and at_least(0, 50, 0)


# --- gate 1 ------------------------------------------------------------------

@pytest.mark.parametrize("em_oracle, n_lower, em_ok, bits_ok", [
    (8, 35, True, True),     # +5 tasks = 10 points exactly; 35/50 = 70% exactly
    (7, 35, False, True),    # +4 tasks = 8 points
    (8, 34, True, False),    # 34/50 = 68%
    (3, 50, False, True),    # oracle EM equal to none
])
def test_gate_oracle_boundaries(cfg, em_oracle, n_lower, em_ok, bits_ok):
    none = rows_for("none", 3, [5.0] * N)
    oracle_bits = [1.0] * n_lower + [5.0] * (N - n_lower)   # equal bits are not "lower"
    g = gate_oracle(none + rows_for("oracle", em_oracle, oracle_bits), cfg)
    assert (g["em_passed"], g["bits_passed"], g["passed"]) == (em_ok, bits_ok, em_ok and bits_ok)
    assert g["tasks_lower"] == n_lower and g["em_gain_tasks"] == em_oracle - 3


def test_gate_oracle_pairs_by_task_not_by_order(cfg):
    none = rows_for("none", 0, [5.0] * N)
    oracle = rows_for("oracle", 5, [1.0] * N)[::-1]
    assert gate_oracle(none + oracle, cfg)["passed"]


def test_gate_oracle_refuses_unpaired_or_wrong_size(cfg):
    with pytest.raises(ValueError, match="task sets differ"):
        gate_oracle(rows_for("none", 0) + rows_for("oracle", 5)[:-1], cfg)
    with pytest.raises(ValueError, match="gates are set for 50"):
        gate_oracle(rows_for("none", 0, n=40) + rows_for("oracle", 5, n=40), cfg)
    with pytest.raises(ValueError, match="two none rows"):
        gate_oracle(rows_for("none", 0) + rows_for("none", 0)[:1] + rows_for("oracle", 5), cfg)


# --- gate 2 ------------------------------------------------------------------

@pytest.mark.parametrize("em, passed", [(3, True), (2, False), (0, False)])
def test_gate_no_context_boundaries(cfg, em, passed):
    g = gate_no_context(rows_for("none", em, em_standard=1), cfg)
    assert g["passed"] is passed
    assert g["em_standard_reported"] == 1   # reported, never gated


def test_gate_no_context_ignores_the_benchmark_cursor(cfg):
    assert not gate_no_context(rows_for("none", 2, em_standard=50), cfg)["passed"]


# --- gate 3 ------------------------------------------------------------------

def both(cond_em: dict[str, int]) -> list[dict]:
    return [r for cond, em in cond_em.items() for r in rows_for(cond, em)]


@pytest.mark.parametrize("native, decision", [
    ({"bm25": 13, "oracle": 23}, "native"),   # +3 tasks = 6 points in both
    ({"bm25": 13, "oracle": 22}, "plain"),    # +2 in oracle
    ({"bm25": 30, "oracle": 20}, "plain"),    # a large gain in one condition is not enough
    ({"bm25": 8, "oracle": 18}, "plain"),     # native worse
])
def test_gate_format_boundaries(cfg, native, decision):
    g = gate_format(both({"bm25": 10, "oracle": 20}), both(native), cfg)
    assert g["decision"] == decision


def test_gate_format_needs_paired_runs(cfg):
    with pytest.raises(ValueError, match="gate 3"):
        gate_format(both({"bm25": 10, "oracle": 20}), rows_for("bm25", 13), cfg)


# --- the margins file --------------------------------------------------------

def test_load_gates_rejects_missing_keys_and_other_cursors(tmp_path):
    text = GATES.read_text()
    p = tmp_path / "g.toml"
    p.write_text(text.replace("min_tasks_lower_pct = 70", ""))
    with pytest.raises(ValueError, match="min_tasks_lower_pct"):
        load_gates(p)
    p.write_text(text.replace('cursor = "backed_up"', 'cursor = "standard"'))
    with pytest.raises(ValueError, match="backed-up"):
        load_gates(p)


# --- formats (added 18 Dec 2026, AI-written) -----------------------------------

def run_meta(fmt=None, model="qwen"):
    config = {"model": model}
    if fmt is not None:
        config["prompt_format"] = fmt
    return {"config": config}


def test_check_run_formats():
    from rca.gates import check_run_formats

    check_run_formats(run_meta("plain"))
    check_run_formats(run_meta())                                  # runs from before the pilot
    check_run_formats(run_meta("plain"), run_meta("native"))
    with pytest.raises(ValueError, match="main run uses the native format"):
        check_run_formats(run_meta("native"))
    with pytest.raises(ValueError, match="--native run uses the plain format"):
        check_run_formats(run_meta("plain"), run_meta("plain"))
    with pytest.raises(ValueError, match="different models"):
        check_run_formats(run_meta("plain"), run_meta("native", model="gemma"))
