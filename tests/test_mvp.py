"""Tests for the MVP runner's row logic, resuming and summary.

AI-written (Claude Code, 9 Dec 2026), disclosed in the AI-use log.

CPU only. Scoring and generation are stubs, so no model is loaded. The
tokeniser test checks, on the real MVP prompts, that the ".name" span always
falls on token boundaries.
"""

import json
import os
from pathlib import Path

import pytest

from rca.generation import first_line
from rca.mvp import (
    check_resume,
    check_shared_counts,
    prune_for_resume,
    run_row,
    split_completion,
    summarise,
    target_spans,
)
from rca.surprisal import TokenScore, completion_positions

FYP = Path(os.environ.get("FYP", "/vol/research/Noah_Dias_FYP"))


# --- target spans ------------------------------------------------------------

@pytest.mark.parametrize("completion, name", [
    (".concatenate([a, b]))\n", "concatenate"),
    (".max_len\n", "max_len"),
    (".FluxBinner(width_s=2)\n", "FluxBinner"),
    ("._private\n", "_private"),
])
def test_target_spans(completion, name):
    s = target_spans(completion)
    assert s["name"] == name
    assert completion[slice(*s["dot_name"])] == "." + name
    assert completion[slice(*s["name_only"])] == name


@pytest.mark.parametrize("bad", ["concatenate()\n", ".concatenate()", ".(x)\n"])
def test_target_spans_rejects_other_shapes(bad):
    with pytest.raises(ValueError):
        target_spans(bad)


def test_split_completion():
    assert split_completion(".foo(1)\n") == "foo(1)"


def test_first_line():
    assert first_line("a.b()\n    c\n") == "a.b()"
    assert first_line("no newline") == "no newline"
    assert first_line("\nx") == ""


# --- one row with stubs ------------------------------------------------------

def fake_tokens(completion: str, pieces: list[str], bits: list[float]) -> list[TokenScore]:
    """TokenScores for `pieces`, which must join to `completion`."""
    assert "".join(pieces) == completion
    out, pos = [], 0
    for i, (p, b) in enumerate(zip(pieces, bits)):
        out.append(TokenScore(100 + i, i, p, pos, pos + len(p), b, False))
        pos += len(p)
    return out


def make_row(**kw) -> dict:
    row = {
        "task_id": "project_cc_python/1", "repo_id": "o-r-abc1234", "file": "m.py",
        "condition": "oracle", "context": "x = numpy", "completion": ".concatenate(a)\n",
        "context_tokens": 3, "prefix_tokens": 3, "retrieved_tokens": 0,
        "relevant_packed": True, "first_relevant_rank": 1, "n_spans": 1,
    }
    row.update(kw)
    return row


def test_run_row_measures_both_cursors():
    row = make_row()
    pieces = [".con", "catenate", "(a", ")\n"]
    calls = []

    def score(context, completion):
        assert (context, completion) == (row["context"], row["completion"])
        return fake_tokens(completion, pieces, [3.0, 1.0, 0.5, 0.25])

    def generate(prompt):
        calls.append(prompt)
        # from the backed-up cursor the model writes the dot; from the standard cursor it doesn't
        return ".concatenate(a)\n    y = 2\n" if prompt == "x = numpy" else "concatenate(b)\n"

    result, tokens = run_row(row, score=score, generate=generate)
    assert calls == ["x = numpy", "x = numpy."]
    assert result["em"] is True                        # ".concatenate(a)" == ".concatenate(a)"
    assert result["em_standard"] is False              # "concatenate(b)" != "concatenate(a)"
    assert result["generated"] == ".concatenate(a)"
    assert result["generated_raw"] == ".concatenate(a)\n    y = 2\n"
    assert result["target"] == "concatenate"
    assert result["target_bits"]["bits"] == 4.0        # ".con" + "catenate", exact
    assert result["target_bits"]["exact"] is True
    assert result["name_bits"]["bits"] == 4.0          # ".con" spills before the name
    assert result["name_bits"]["exact"] is False
    assert result["line_bits"] == 4.75
    assert result["line_tokens"] == 4
    for k in ("task_id", "condition", "relevant_packed", "first_relevant_rank", "retrieved_tokens"):
        assert result[k] == row[k]
    assert [t["text"] for t in tokens] == pieces
    assert all(t["condition"] == "oracle" for t in tokens)
    json.dumps(result)  # must be serialisable


def test_run_row_exact_match_ignores_surrounding_whitespace():
    row = make_row()
    tokens = lambda c, comp: fake_tokens(comp, [".concatenate", "(a)\n"], [1.0, 1.0])
    result, _ = run_row(row, score=tokens, generate=lambda p: "  .concatenate(a)  \n" if p == "x = numpy"
                        else "concatenate(a)")
    assert result["em"] and result["em_standard"]


def test_run_row_without_the_benchmark_cursor():
    """Added 22 Dec 2026: one generation, and None (not False) for what was not measured."""
    calls = []
    tokens = lambda c, comp: fake_tokens(comp, [".concatenate", "(a)\n"], [1.0, 1.0])
    result, _ = run_row(make_row(), score=tokens, generate=lambda p: calls.append(p) or ".concatenate(a)\n",
                        standard_cursor=False)
    assert calls == ["x = numpy"] and result["em"] is True
    assert result["em_standard"] is result["generated_standard"] is result["generated_standard_raw"] is None
    assert summarise([result])["conditions"]["oracle"]["em_standard"] is None


# --- resuming ----------------------------------------------------------------

def write_lines(path: Path, rows: list[dict], tail: str = "") -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + tail, encoding="utf-8")


def test_prune_for_resume_keeps_finished_pairs(tmp_path):
    write_lines(tmp_path / "results.jsonl",
                [{"task_id": "t1", "condition": "none"}, {"task_id": "t1", "condition": "bm25"}],
                tail='{"task_id": "t1", "cond')                        # cut short mid-write
    write_lines(tmp_path / "tokens.jsonl",
                [{"task_id": "t1", "condition": "none", "bits": 1},
                 {"task_id": "t1", "condition": "bm25", "bits": 2},
                 {"task_id": "t1", "condition": "oracle", "bits": 3}])  # no result: drop
    done = prune_for_resume(tmp_path)
    assert done == {("t1", "none"), ("t1", "bm25")}
    results = (tmp_path / "results.jsonl").read_text().splitlines()
    tokens = [json.loads(x) for x in (tmp_path / "tokens.jsonl").read_text().splitlines()]
    assert len(results) == 2
    assert [t["condition"] for t in tokens] == ["none", "bm25"]


def test_prune_for_resume_on_empty_folder(tmp_path):
    assert prune_for_resume(tmp_path) == set()


def test_prune_for_resume_refuses_duplicates(tmp_path):
    write_lines(tmp_path / "results.jsonl", [{"task_id": "t1", "condition": "none"}] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        prune_for_resume(tmp_path)


def test_check_resume():
    meta = {"config": {"prompts_sha256": "abc", "model": "qwen", "max_new_tokens": 64},
            "git": {"commit": "1234567890"}}
    ok = dict(prompts_sha256="abc", model="qwen", max_new_tokens=64, commit="1234567890")
    check_resume(meta, **ok)
    for change, message in [({"prompts_sha256": "xyz"}, "prompts file"), ({"model": "gemma"}, "model"),
                            ({"max_new_tokens": 48}, "max_new_tokens"), ({"commit": "999"}, "commit")]:
        with pytest.raises(ValueError, match=message):
            check_resume(meta, **{**ok, **change})


# --- summary -----------------------------------------------------------------

def result(task, cond, bits, em=False, em_std=False, packed=False, exact=True, line_bits=10.0):
    return {"task_id": task, "condition": cond, "em": em, "em_standard": em_std,
            "line_bits": line_bits, "relevant_packed": packed,
            "target_bits": {"bits": bits, "exact": exact}}


def test_summarise_by_hand():
    rows = [
        result("a", "none", 10.0, em_std=True, line_bits=20.0),
        result("b", "none", 6.0, em=True, line_bits=12.0),
        result("a", "oracle", 1.0, em=True, em_std=True, line_bits=4.0),
        result("b", "oracle", 8.0, exact=False, line_bits=14.0),
        result("a", "bm25", 4.0, packed=True),
        result("b", "bm25", 6.0, em=True, packed=False),
    ]
    s = summarise(rows)
    assert list(s["conditions"]) == ["none", "bm25", "oracle"]     # CONDITIONS order, random absent
    none, oracle = s["conditions"]["none"], s["conditions"]["oracle"]
    assert (none["n"], none["em"], none["em_standard"]) == (2, 1, 1)
    assert none["line_bits_mean"] == 16.0
    assert (none["target_bits_mean"], none["target_bits_median"]) == (8.0, 8.0)
    assert (oracle["em"], oracle["target_span_not_exact"]) == (1, 1)
    # drops: a 10 - 1 = 9, b 6 - 8 = -2
    p = s["paired_vs_none"]["oracle"]
    assert (p["n"], p["target_bits_drop_mean"], p["tasks_lower"]) == (2, 3.5, 1)
    assert (p["em_gained"], p["em_lost"]) == (1, 1)
    # bm25 drops: a 10 - 4 = 6, b 6 - 6 = 0 (not lower)
    q = s["paired_vs_none"]["bm25"]
    assert (q["target_bits_drop_mean"], q["tasks_lower"], q["em_gained"], q["em_lost"]) == (3.0, 1, 0, 0)
    assert "bm25_by_target_in_retrieved" not in s  # rows without the flag (old prompt files)
    split = s["bm25_by_relevant_packed"]
    assert (split["packed"]["n"], split["packed"]["target_bits_mean"]) == (1, 4.0)
    assert (split["not_packed"]["n"], split["not_packed"]["em"]) == (1, 1)


def test_summarise_splits_bm25_by_target_shown():
    rows = [result("a", "bm25", 1.0, em=True), result("b", "bm25", 7.0), result("c", "bm25", 5.0)]
    for r, shown in zip(rows, [True, False, False]):
        r["target_in_retrieved"] = shown
    split = summarise(rows)["bm25_by_target_in_retrieved"]
    assert (split["name_shown"]["n"], split["name_shown"]["em"]) == (1, 1)
    assert (split["name_not_shown"]["n"], split["name_not_shown"]["target_bits_mean"]) == (2, 6.0)


def test_run_row_copies_target_in_retrieved():
    stub = lambda c, comp: fake_tokens(comp, [".concatenate", "(a)\n"], [1.0, 1.0])
    gen = lambda p: ""
    assert run_row(make_row(target_in_retrieved=True), score=stub, generate=gen)[0]["target_in_retrieved"] is True
    assert run_row(make_row(), score=stub, generate=gen)[0]["target_in_retrieved"] is None


def test_summarise_oracle_position_by_hand():
    """Added 18 Dec 2026 (pilot, report-only)."""
    rows = [
        result("a", "oracle_first", 3.0), result("a", "oracle_last", 1.0, em=True),
        result("b", "oracle_first", 2.0, em=True), result("b", "oracle_last", 2.0, em=True),
        result("c", "oracle_first", 0.5, em=True), result("c", "oracle_last", 4.5),
        result("a", "none", 9.0), result("b", "none", 9.0), result("c", "none", 9.0),
    ]
    s = summarise(rows)
    assert list(s["conditions"]) == ["none", "oracle_first", "oracle_last"]
    o = s["oracle_position"]
    # first - last: a +2, b 0, c -4
    assert (o["n"], o["first_minus_last_mean"], o["first_minus_last_median"]) == (3, -0.667, 0.0)  # _mean rounds to 3 places
    assert (o["first_target_bits_mean"], o["last_target_bits_mean"]) == (1.833, 2.5)
    assert (o["tasks_first_higher"], o["em_first"], o["em_last"]) == (1, 2, 2)
    assert (o["em_first_only"], o["em_last_only"]) == (1, 1)
    assert s["paired_vs_none"]["oracle_last"]["tasks_lower"] == 3


def test_run_row_copies_pilot_fields():
    stub = lambda c, comp: fake_tokens(comp, [".concatenate", "(a)\n"], [1.0, 1.0])
    gen = lambda p: ""
    row = make_row(condition="oracle_first", prompt_format="plain", oracle_tokens=40, filler_tokens=2000,
                   tokens_by_model={"gemma": {"context": 10, "retrieved": 5, "prefix": 4}})
    r = run_row(row, score=stub, generate=gen)[0]
    assert (r["prompt_format"], r["oracle_tokens"], r["filler_tokens"]) == ("plain", 40, 2000)
    assert r["tokens_by_model"]["gemma"]["context"] == 10
    old = run_row(make_row(), score=stub, generate=gen)[0]  # prompt files from before 18 Dec
    assert old["prompt_format"] is None and old["tokens_by_model"] is None


class CharTokenizer:
    """One token per character."""
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": list(range(len(text)))}


def test_check_shared_counts():
    rows = [{"task_id": "t1", "condition": "none", "context": "abc", "context_tokens": 3},
            {"task_id": "t1", "condition": "oracle", "context": "abcdef", "context_tokens": 6}]
    check_shared_counts(rows, CharTokenizer())
    rows[1]["context_tokens"] = 5
    with pytest.raises(ValueError, match="t1 oracle: this tokeniser counts 6 context tokens, the prompt file 5"):
        check_shared_counts(rows, CharTokenizer())


# --- the real MVP prompts under the real tokeniser ---------------------------

@pytest.fixture(scope="module", params=["qwen", "gemma", "qwen_base"])
def tok(request):
    from rca.models import load_tokenizer

    try:
        return load_tokenizer(request.param)
    except Exception as exc:
        pytest.skip(f"tokeniser {request.param} unavailable: {exc}")


@pytest.mark.tokenizers
@pytest.mark.data
def test_dot_name_span_falls_on_token_boundaries(tok):
    """For every MVP task, ".name" is a whole number of tokens: one token
    starts at the dot and one ends at the end of the name."""
    path = FYP / "data" / "cceval" / "mvp_prompts_qwen.jsonl"
    if not path.exists():
        pytest.skip(f"{path} not found")
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["condition"] == "none"]
    assert len(rows) == 50
    not_exact = []
    for r in rows:
        text = r["context"] + r["completion"]
        boundary = len(r["context"])
        offsets = [tuple(o) for o in tok(text, return_offsets_mapping=True)["offset_mapping"]]
        positions = completion_positions(offsets, boundary)
        starts = {offsets[p][0] - boundary for p in positions}
        ends = {offsets[p][1] - boundary for p in positions}
        lo, hi = target_spans(r["completion"])["dot_name"]
        if lo not in starts or hi not in ends:
            not_exact.append((r["task_id"], r["completion"][:hi + 3]))
    assert not_exact == []
