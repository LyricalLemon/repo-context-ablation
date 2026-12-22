"""Tests for the prompt packer and the four MVP conditions.

AI-written (Claude Code, 4 Dec 2026), disclosed in the AI-use log.

CPU only. A stub tokeniser counts whitespace-separated words, so budgets can
be checked by hand; one test uses the real Qwen tokeniser.
"""

import pytest

from rca.chunking import Chunk, fixed_windows, split_lines
from rca.conditions import (
    ALL_CONDITIONS,
    CONDITIONS,
    PILOT_CONDITIONS,
    Config,
    build_task_prompts,
    mentions,
    pack_filler,
)
from rca.data.cceval import Task
from rca.packer import count_tokens, cut_prefix, cut_snippet_end, merge_spans, pack
from rca.prompt import native_prompt, plain_prompt, render_snippets, render_snippets_native
from rca.symbols import RepoSymbols, resolve


class WordTokenizer:
    """One token per whitespace-separated word."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}


W = WordTokenizer()
PILOT = CONDITIONS + PILOT_CONDITIONS


def numbered(n: int, prefix: str = "line") -> str:
    """n lines of two words each: 'line0 x', 'line1 x', ..."""
    return "".join(f"{prefix}{i} x\n" for i in range(n))


# --- prompt format ------------------------------------------------------------

def test_plain_prompt_unchanged_and_block_matches():
    snippets = [("a.py", "x = 1"), ("b.py", "y = 2\n")]
    p = plain_prompt(snippets, "c.py", "import a\n")
    assert p == "# file: a.py\nx = 1\n\n# file: b.py\ny = 2\n\n# file: c.py\nimport a\n"
    assert p.startswith(render_snippets(snippets) + "\n# file: c.py\n")
    assert plain_prompt([], "c.py", "z\n") == "# file: c.py\nz\n"


# --- merge_spans ---------------------------------------------------------------

FILES = {"a.py": numbered(60), "b.py": numbered(30, "b")}
WIN = {c.id: c for c in fixed_windows(FILES)}  # a.py:0-20, 10-30, ..., b.py:0-20, 10-30


def test_overlapping_and_touching_chunks_merge():
    spans = merge_spans([(WIN["a.py:0-20"], 3), (WIN["a.py:10-30"], 1), (WIN["a.py:30-50"], 2)], FILES)
    assert [(s.file, s.start_line, s.end_line, s.best_rank) for s in spans] == [("a.py", 0, 50, 1)]
    assert spans[0].text == "".join(split_lines(FILES["a.py"])[0:50])


def test_separate_chunks_stay_apart_and_best_is_last():
    spans = merge_spans([(WIN["a.py:0-20"], 1), (WIN["a.py:40-60"], 3), (WIN["b.py:0-20"], 2)], FILES)
    assert [(s.file, s.start_line, s.best_rank) for s in spans] == [("a.py", 40, 3), ("b.py", 0, 2), ("a.py", 0, 1)]
    text = "".join(s.text for s in spans)
    assert len(split_lines(text)) == len(set(split_lines(text)))  # no line repeats


# --- pack ----------------------------------------------------------------------

def test_pack_never_exceeds_budget_and_merges():
    ranked = list(WIN.values())
    for budget in (0, 10, 45, 50, 100, 500):
        p = pack(W, ranked, FILES, budget, min_remaining=1)
        assert p.tokens <= budget
        assert p.tokens == count_tokens(W, render_snippets(p.snippets))
    p = pack(W, ranked, FILES, 500, min_remaining=1)
    # everything fits once merged: 60 + 30 lines of 2 words, plus 3 words per header
    assert p.tokens == 2 * 90 + 3 * 2
    assert [s.file for s in p.spans] == ["b.py", "a.py"]


def test_pack_skips_a_big_chunk_and_takes_a_smaller_one():
    files = {"big.py": numbered(20), "small.py": numbered(3)}
    big = Chunk("big.py", 0, 20, files["big.py"])       # 40 words + 3 for the header
    small = Chunk("small.py", 0, 3, files["small.py"])  # 6 words + 3
    p = pack(W, [big, small], files, 20, min_remaining=1)
    assert p.chunk_ids == ["small.py:0-3"] and p.skipped == 1 and p.tokens == 9


def test_pack_overlapping_chunk_costs_only_new_lines():
    first = pack(W, [WIN["a.py:0-20"]], FILES, 1000, min_remaining=1)
    both = pack(W, [WIN["a.py:0-20"], WIN["a.py:10-30"]], FILES, 1000, min_remaining=1)
    assert both.tokens - first.tokens == 2 * 10  # 10 new lines, no new header


def test_pack_empty_ranking():
    p = pack(W, [], FILES, 100)
    assert p.snippets == [] and p.tokens == 0 and p.chunk_ids == []


def test_pack_stops_when_little_room_is_left():
    p = pack(W, list(WIN.values()), FILES, 50, min_remaining=32)
    assert p.tokens <= 50 and len(p.chunk_ids) == 1  # 43 used, 7 left < 32


# --- cuts ----------------------------------------------------------------------

def test_cut_prefix_unchanged_under_budget():
    assert cut_prefix(W, numbered(5), 10) == (numbered(5), 0, False)


def test_cut_prefix_drops_whole_lines_from_start():
    text = numbered(50)
    out, dropped, mid = cut_prefix(W, text, 21)
    assert text.endswith(out) and out.startswith("line40 ")
    assert (dropped, mid) == (40, False) and count_tokens(W, out) == 20


def test_cut_prefix_mid_line_fallback():
    text = "a b\n" + " ".join(f"w{i}" for i in range(30))  # last line: 30 words, no newline
    out, dropped, mid = cut_prefix(W, text, 10)
    assert mid and dropped == 1 and count_tokens(W, out) <= 10 and text.endswith(out)


def test_cut_snippet_end_keeps_the_header():
    text = "class Foo:\n" + numbered(40, "    attr")
    out, dropped = cut_snippet_end(W, "m.py", text, 20)
    assert out.startswith("class Foo:\n") and text.startswith(out)
    assert count_tokens(W, render_snippets([("m.py", out)])) <= 20 and dropped > 0
    assert cut_snippet_end(W, "m.py", "a b\n", 20) == ("a b\n", 0)


# --- build_task_prompts --------------------------------------------------------

def repo() -> dict[str, str]:
    files = {f"pkg/filler{j}.py": "".join(f"value_{j}_{i} = compute_{i}(other)\n" for i in range(60))
             for j in range(4)}
    files["pkg/util.py"] = ("import os\n\n" + "".join(f"# note {i}\n" for i in range(30))
                            + "def helper(x):\n    return os.path.join(x, 'helper')\n")
    files["main.py"] = "from pkg import util\n\ndef run(x):\n    return util.helper(x)\n"
    return files


def task_and_row(files):
    prompt = "from pkg import util\n\ndef run(x):\n    return util."
    task = Task("t/1", "r", "main.py", 0, prompt, "helper(x)")
    res = resolve(RepoSymbols.from_files(files), "main.py", prompt, "helper(x)")
    assert res.status == "unique"
    return task, res.to_dict()


def test_build_task_prompts_conditions():
    files = repo()
    task, row = task_and_row(files)
    rows = build_task_prompts(task, row, files, W, Config(budget=120, prefix_budget=100))
    by = {r["condition"]: r for r in rows}
    assert [r["condition"] for r in rows] == list(CONDITIONS)
    for r in rows:
        assert r["context"].endswith("# file: main.py\nfrom pkg import util\n\ndef run(x):\n    return util")
        assert (r["context"] + r["completion"]).endswith("return util.helper(x)\n")
        assert r["retrieved_tokens"] <= 120
        assert not any(c.startswith("main.py:") for c in r["chunks"])  # current file never indexed
    assert by["none"]["retrieved_tokens"] == 0 and by["none"]["chunks"] == []
    assert "def helper(x):" in by["oracle"]["context"] and by["oracle"]["oracle_lines_dropped"] == 0
    assert not by["random"]["relevant_packed"]
    assert by["random"]["retrieved_tokens"] > 0
    assert by["bm25"]["first_relevant_rank"] is not None and by["bm25"]["n_relevant"] >= 1


def test_random_condition_is_deterministic_per_task():
    files = repo()
    task, row = task_and_row(files)
    cfg = Config(budget=200)
    other_task = Task("t/2", task.repo_id, task.file, 0, task.prompt, task.groundtruth)
    first = build_task_prompts(task, row, files, W, cfg)[1]
    again = build_task_prompts(task, row, files, W, cfg)[1]
    other = build_task_prompts(other_task, row, files, W, cfg)[1]
    assert first["condition"] == "random"
    assert first["chunks"] == again["chunks"]
    assert first["chunks"] != other["chunks"]


@pytest.mark.parametrize("text, found", [
    ("return util.helper(x)", True),
    ("helper = 1", True),
    ("helpers = []", False),
    ("my_helper()", False),
    ("helper_tools.run()", False),
    ("x = 'helper'", True),       # inside a string still shows the name
    ("pkg/helper/io.py", True),   # a path segment
    ("pkg/helper_io.py", False),
])
def test_mentions_whole_identifier(text, found):
    assert mentions("helper", text) is found


def test_random_never_shows_the_target_name():
    """Added 9 Dec 2026: chunks that use the name, or whose path names it, are
    left out of random, while bm25 may still retrieve them."""
    files = repo()
    files["pkg/caller.py"] = "".join(f"y_{i} = util.helper(z_{i})\n" for i in range(30))
    files["pkg/helper/io.py"] = "".join(f"plain_{i} = {i}\n" for i in range(30))
    task, row = task_and_row(files)
    for seed in range(20):  # many shuffles, so the rule is tested, not luck
        rows = build_task_prompts(task, row, files, W, Config(budget=400, prefix_budget=100, seed=seed))
        by = {r["condition"]: r for r in rows}
        r = by["random"]
        block = r["context"][:r["retrieved_chars"]]
        assert r["retrieved_tokens"] > 0
        assert not mentions("helper", block) and r["target_in_retrieved"] is False
        assert not any(c.startswith(("pkg/caller.py:", "pkg/helper/io.py:")) for c in r["chunks"])
        assert by["oracle"]["target_in_retrieved"] is True
        assert by["none"]["target_in_retrieved"] is False
    # bm25 is not filtered: the query mentions util, so caller chunks can rank
    assert by["bm25"]["target_in_retrieved"] == mentions("helper", by["bm25"]["context"][:by["bm25"]["retrieved_chars"]])


# --- pilot additions (18 Dec 2026, AI-written) ---------------------------------

def test_native_prompt_format():
    """Qwen2.5-Coder report, Figure 4, left to right: one marker per line, no blank line between files."""
    snippets = [("a.py", "x = 1"), ("b.py", "y = 2\n")]
    p = native_prompt(snippets, "owner/repo", "c.py", "import a\n")
    assert p == ("<|repo_name|>owner/repo\n<|file_sep|>a.py\nx = 1\n<|file_sep|>b.py\ny = 2\n"
                 "<|file_sep|>c.py\nimport a\n")
    assert p == "<|repo_name|>owner/repo\n" + render_snippets_native(snippets) + "<|file_sep|>c.py\nimport a\n"
    assert native_prompt([], "o/r", "c.py", "z") == "<|repo_name|>o/r\n<|file_sep|>c.py\nz"


def block_of(r):
    return r["context"][r["block_offset"]:r["block_offset"] + r["retrieved_chars"]]


def test_mvp_conditions_unchanged_by_pilot_options():
    files = repo()
    task, row = task_and_row(files)
    cfg = Config(budget=200, prefix_budget=100)
    mvp = build_task_prompts(task, row, files, W, cfg)
    full = build_task_prompts(task, row, files, W, cfg, conditions=ALL_CONDITIONS,
                              repo_name="o/r", native_conditions=CONDITIONS)
    assert [r["condition"] for r in mvp] == list(CONDITIONS)
    assert full[:4] == mvp  # same rows, same order, whatever else is built
    assert all(r["prompt_format"] == "plain" and r["block_offset"] == 0 and r["header_tokens"] == 0 for r in mvp)


def test_oracle_position_by_hand():
    files = repo()
    files["pkg/caller.py"] = "".join(f"y_{i} = util.helper(z_{i})\n" for i in range(30))
    task, row = task_and_row(files)
    for seed in range(10):
        cfg = Config(budget=150, prefix_budget=100, seed=seed)
        rows = build_task_prompts(task, row, files, W, cfg, conditions=ALL_CONDITIONS)
        by = {r["condition"]: r for r in rows}
        first, last, oracle = by["oracle_first"], by["oracle_last"], by["oracle"]
        oracle_block = block_of(oracle)
        assert block_of(first).startswith(oracle_block + "\n")   # definition farthest from the cursor
        assert block_of(last).endswith("\n" + oracle_block)      # definition next to the current file
        assert first["chunks"] == last["chunks"] and first["chunks"]  # identical, non-empty filler
        assert first["filler_tokens"] == last["filler_tokens"] > 0
        assert first["oracle_tokens"] == oracle["oracle_tokens"] == oracle["retrieved_tokens"]
        for r in (first, last):
            assert r["retrieved_tokens"] <= 150
            assert r["relevant_packed"] and r["target_in_retrieved"]
            assert 2 <= r["n_spans"] <= len(r["chunks"]) + 1  # filler spans (merged) + the definition
            filler = block_of(r).replace(oracle_block, "")
            assert not mentions("helper", filler)                # filler follows the random rules
            assert not any(c.startswith("pkg/caller.py:") for c in r["chunks"])
        # filler comes from the same shuffle as random: it is a subset of random's chunks
        assert set(first["chunks"]) <= set(by["random"]["chunks"])


class JoinPenaltyTokenizer:
    """Words, plus 5 tokens for every blank line: joining two snippets costs extra,
    so the filler first packed for the room left is too big and must shrink."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split()) + 5 * text.count("\n\n")))}


def test_pack_filler_shrinks_until_both_positions_fit():
    jt = JoinPenaltyTokenizer()
    files = {"f.py": numbered(40)}
    oracle = ("o.py", "def helper(x):\n    return x\n")
    for budget in (20, 33, 47, 60, 95):
        f = pack_filler(jt, fixed_windows(files), files, oracle, budget)
        for order in ([oracle] + f.snippets, f.snippets + [oracle]):
            assert count_tokens(jt, render_snippets(order)) <= budget


def test_native_rows_share_snippets_with_plain():
    files = repo()
    task, row = task_and_row(files)
    rows = build_task_prompts(task, row, files, W, Config(budget=200, prefix_budget=100),
                              conditions=PILOT, repo_name="owner/repo", native_conditions=CONDITIONS)
    plain = {r["condition"]: r for r in rows if r["prompt_format"] == "plain"}
    native = {r["condition"]: r for r in rows if r["prompt_format"] == "native"}
    assert list(native) == list(CONDITIONS) and list(plain) == list(PILOT)
    for cond, n in native.items():
        p = plain[cond]
        assert n["context"].startswith("<|repo_name|>owner/repo\n")
        assert n["context"].endswith("<|file_sep|>main.py\nfrom pkg import util\n\ndef run(x):\n    return util")
        assert n["completion"] == p["completion"] and n["chunks"] == p["chunks"]
        assert n["block_offset"] == len("<|repo_name|>owner/repo\n") and n["header_tokens"] == 1
        # the same snippets: re-render the native block's pieces in the plain format
        pieces = [piece.partition("\n") for piece in block_of(n).split("<|file_sep|>")[1:]]
        assert render_snippets([(path, text) for path, _, text in pieces]) == block_of(p) or cond == "none"
        assert n["retrieved_tokens"] <= p["retrieved_tokens"] <= 200  # native headers are shorter
        assert n["target_in_retrieved"] == p["target_in_retrieved"]


def test_build_task_prompts_refuses_bad_options():
    files = repo()
    task, row = task_and_row(files)
    cfg = Config(budget=200)
    with pytest.raises(ValueError, match="unknown conditions"):
        build_task_prompts(task, row, files, W, cfg, conditions=("oracle_middle",))
    with pytest.raises(ValueError, match="need repo_name"):
        build_task_prompts(task, row, files, W, cfg, native_conditions=("bm25",))
    with pytest.raises(ValueError, match="also be built in the plain format"):
        build_task_prompts(task, row, files, W, cfg, conditions=("none",), repo_name="o/r",
                           native_conditions=("bm25",))


# --- real tokeniser ----------------------------------------------------------

@pytest.fixture(scope="module")
def qwen():
    from rca.models import load_tokenizer

    try:
        return load_tokenizer("qwen")
    except Exception as exc:  # not on a lab machine, or cache missing
        pytest.skip(f"tokeniser qwen unavailable: {exc}")


@pytest.mark.tokenizers
def test_qwen_budget_is_respected(qwen):
    files = {f"m{j}.py": "".join(f"def f_{j}_{i}(a, b):\n    return a * {i} + b\n" for i in range(200))
             for j in range(5)}
    ranked = fixed_windows(files)
    p = pack(qwen, ranked, files, 2048)
    assert 2048 - 300 < p.tokens <= 2048
    assert p.tokens == count_tokens(qwen, render_snippets(p.snippets))


@pytest.mark.tokenizers
def test_qwen_native_markers_are_single_tokens(qwen):
    """<|repo_name|> is 151663 and <|file_sep|> 151664 (Qwen2.5-Coder report, Table 2)."""
    p = native_prompt([("a.py", "x = 1"), ("b.py", "y = 2")], "owner/repo", "c.py", "import a\n")
    ids = qwen(p, add_special_tokens=False)["input_ids"]
    assert ids.count(151663) == 1 and ids.count(151664) == 3
    assert count_tokens(qwen, "<|repo_name|>owner/repo\n") == 1 + count_tokens(qwen, "owner/repo\n")
