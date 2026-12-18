"""Tests for task sampling, the backed-up cursor and the straddle check.

AI-written (Claude Code, 26 Nov 2026), disclosed in the AI-use log.

CPU only. The Qwen test needs the pinned tokeniser in the local cache.
"""

import random

import pytest

from rca.prompt import backed_up_cursor
from rca.sampling import sample_one_per_repo
from rca.surprisal import first_token_straddles

# 10 repositories with 1 to 10 tasks each
ROWS = [{"repo_id": f"r{r}", "task_id": f"t{r}_{i}"} for r in range(10) for i in range(r + 1)]


# --- sample_one_per_repo -------------------------------------------------------

def test_one_task_per_repo_and_exactly_n():
    s = sample_one_per_repo(ROWS, 6, seed=0)
    assert len(s) == 6
    assert len({r["repo_id"] for r in s}) == 6
    assert all(r in ROWS for r in s)


def test_deterministic_for_a_seed():
    assert sample_one_per_repo(ROWS, 6, seed=0) == sample_one_per_repo(ROWS, 6, seed=0)


def test_independent_of_row_order():
    shuffled = ROWS[:]
    random.Random(1).shuffle(shuffled)
    assert sample_one_per_repo(shuffled, 6, seed=0) == sample_one_per_repo(ROWS, 6, seed=0)


def test_different_seed_gives_different_sample():
    assert sample_one_per_repo(ROWS, 6, seed=0) != sample_one_per_repo(ROWS, 6, seed=1)


def test_all_repos_when_n_equals_repo_count():
    assert {r["repo_id"] for r in sample_one_per_repo(ROWS, 10, seed=0)} == {f"r{r}" for r in range(10)}


def test_too_few_repos_raises():
    with pytest.raises(ValueError, match="only 10 repositories"):
        sample_one_per_repo(ROWS, 11, seed=0)


# --- backed_up_cursor ---------------------------------------------------------------

def test_backed_up_cursor_split():
    prompt, gt = "x = 1\ny = generator.", "sequence_actual[:, -1]"
    ctx, comp = backed_up_cursor(prompt, gt)
    assert ctx == "x = 1\ny = generator"
    assert comp == ".sequence_actual[:, -1]\n"
    assert ctx + comp == prompt + gt + "\n"


def test_backed_up_cursor_needs_final_dot():
    with pytest.raises(ValueError, match="does not end with '.'"):
        backed_up_cursor("x = foo", "bar")


# --- first_token_straddles --------------------------------------------------------

class StubTokenizer:
    """Returns fixed offsets, as a fast tokeniser's offset_mapping would."""

    def __init__(self, offsets):
        self.offsets = offsets

    def __call__(self, text, return_offsets_mapping=False):
        return {"offset_mapping": self.offsets}


def test_straddle_with_stub_offsets():
    # "x = foo()" + ".bar\n": "x" " =" " foo" "()." "bar" "\n"; boundary 9
    merged = StubTokenizer([(0, 1), (1, 3), (3, 7), (7, 10), (10, 13), (13, 14)])
    assert first_token_straddles(merged, "x = foo()", ".bar\n")
    # "z = obj" + ".m\n": "z" " =" " obj" ".m" "\n"; boundary 7. A zero-width token is ignored.
    clean = StubTokenizer([(0, 0), (0, 1), (1, 3), (3, 7), (7, 9), (9, 10)])
    assert not first_token_straddles(clean, "z = obj", ".m\n")


@pytest.fixture(scope="module")
def qwen():
    from rca.models import load_tokenizer

    try:
        return load_tokenizer("qwen")
    except Exception as exc:  # not on a lab machine, or cache missing
        pytest.skip(f"tokeniser qwen unavailable: {exc}")


@pytest.mark.tokenizers
def test_qwen_merges_closing_paren_into_dot(qwen):
    assert first_token_straddles(qwen, *backed_up_cursor("x = foo().", "bar"))
    assert first_token_straddles(qwen, *backed_up_cursor("y = a[0].", "shape"))


@pytest.mark.tokenizers
def test_qwen_name_receiver_does_not_straddle(qwen):
    assert not first_token_straddles(qwen, *backed_up_cursor("z = obj.", "method()"))


# --- pilot additions (18 Dec 2026, AI-written) ---------------------------------

def test_exclude_repos_removes_whole_repos():
    s = sample_one_per_repo(ROWS, 8, seed=0, exclude_repos={"r8", "r9"})
    assert {r["repo_id"] for r in s} == {f"r{r}" for r in range(8)}  # all that remain


def test_exclusion_is_the_same_as_removing_the_rows():
    excluded = {"r2", "r5", "r7"}
    kept = [r for r in ROWS if r["repo_id"] not in excluded]
    for seed in range(5):
        assert (sample_one_per_repo(ROWS, 5, seed, exclude_repos=excluded)
                == sample_one_per_repo(kept, 5, seed))


def test_too_few_repos_after_exclusion_raises():
    with pytest.raises(ValueError, match="only 8 repositories"):
        sample_one_per_repo(ROWS, 9, seed=0, exclude_repos=["r0", "r1"])


def test_committed_file(tmp_path):
    import subprocess

    from rca.runlog import committed_file

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    f = tmp_path / "gates.toml"
    f.write_text("seed = 1\n")
    assert committed_file(f, tmp_path)["committed"] is False   # untracked
    git("add", "gates.toml")
    assert committed_file(f, tmp_path)["committed"] is False   # staged, not committed
    git("commit", "-q", "-m", "margins")
    state = committed_file(f, tmp_path)
    assert state["committed"] is True and len(state["commit"]) == 40 and state["date"]
    f.write_text("seed = 2\n")
    assert committed_file(f, tmp_path)["committed"] is False   # changed since the commit
