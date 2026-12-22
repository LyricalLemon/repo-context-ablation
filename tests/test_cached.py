"""Tests for context reuse (rca.cached), the newline stop and the runner's report.

AI-written (Claude Code, 22 Dec 2026), disclosed in the AI-use log.

CPU only: a tiny Qwen2 model with random weights and a character tokeniser, so
the shared path can be checked against transformers' own generate and against
the single-pass scoring without a real checkpoint.
"""

import importlib.util
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from rca.cached import SharedContext, supports_shared_context
from rca.generation import first_line, first_newline_reached, greedy_continuation
from rca.surprisal import score_completion

VOCAB = 128  # ASCII


class CharTokenizer:
    """One token per character, with the pieces of the transformers interface used here."""
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text, return_tensors=None, return_offsets_mapping=False, add_special_tokens=True):
        from transformers import BatchEncoding

        ids = [ord(c) for c in text]
        out = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
        if return_offsets_mapping:
            out["offset_mapping"] = torch.tensor([[(i, i + 1) for i in range(len(ids))]])
        return BatchEncoding(out)

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(int(i)) for i in ids if not (skip_special_tokens and int(i) == 0))


class MergingTokenizer(CharTokenizer):
    """Merges ")." into one token, like Qwen, so a completion can straddle the boundary."""

    def __call__(self, text, return_tensors=None, return_offsets_mapping=False, add_special_tokens=True):
        from transformers import BatchEncoding

        ids, offsets, i = [], [], 0
        while i < len(text):
            step = 2 if text[i:i + 2] == ")." else 1
            ids.append(1 if step == 2 else ord(text[i]))
            offsets.append((i, i + step))
            i += step
        out = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
        if return_offsets_mapping:
            out["offset_mapping"] = torch.tensor([offsets])
        return BatchEncoding(out)


def tiny(seed: int) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      bos_token_id=None, eos_token_id=0, pad_token_id=0)
    return Qwen2ForCausalLM(cfg).double().eval()  # float64, so both paths agree to rounding


CONTEXT, COMPLETION = "import a\nx = a", ".run(1)\n"


@pytest.mark.parametrize("seed", range(3))
def test_shared_scores_equal_single_pass_scores(seed):
    model, tok = tiny(seed), CharTokenizer()
    alone = score_completion(model, tok, CONTEXT, COMPLETION)
    shared = SharedContext(model, tok, 16).score(CONTEXT, COMPLETION)
    assert [(t.text, t.start, t.end, t.position) for t in shared] == \
           [(t.text, t.start, t.end, t.position) for t in alone]
    assert [t.bits for t in shared] == pytest.approx([t.bits for t in alone], abs=1e-9)


@pytest.mark.parametrize("seed", range(3))
def test_generation_after_scoring_equals_transformers_generate(seed):
    """Scoring must leave no trace of the true line in the cache."""
    model, tok = tiny(seed), CharTokenizer()
    want = greedy_continuation(model, tok, CONTEXT, 24)
    shared = SharedContext(model, tok, 24, stop_at_newline=False)
    shared.score(CONTEXT, COMPLETION)
    assert shared.generate(CONTEXT) == want
    assert shared.generate(CONTEXT) == want              # the cache is used up; read afresh
    assert shared.generate(CONTEXT + ".") == greedy_continuation(model, tok, CONTEXT + ".", 24)


def test_a_different_prompt_does_not_use_the_held_context():
    model, tok = tiny(0), CharTokenizer()
    shared = SharedContext(model, tok, 12, stop_at_newline=False)
    shared.score(CONTEXT, COMPLETION)
    assert shared.generate("y = b") == greedy_continuation(model, tok, "y = b", 12)


def test_single_token_completion():
    model, tok = tiny(1), CharTokenizer()
    shared = SharedContext(model, tok, 4)
    assert shared.score(CONTEXT, "\n")[0].bits == pytest.approx(
        score_completion(model, tok, CONTEXT, "\n")[0].bits, abs=1e-9)


def test_straddling_token_falls_back_to_the_single_pass():
    model, tok = tiny(2), MergingTokenizer()
    shared = SharedContext(model, tok, 8, stop_at_newline=False)
    got = shared.score("x = f()", ".run\n")
    assert shared.fallbacks == 1 and got[0].straddles
    assert [t.bits for t in got] == [t.bits for t in score_completion(model, tok, "x = f()", ".run\n")]
    assert shared.generate("x = f()") == greedy_continuation(model, tok, "x = f()", 8)


def test_newline_stop_keeps_the_first_line():
    """The tokeniser shows the third character the model writes as a newline, so the stop is exercised."""
    tok = CharTokenizer()
    hit = 0
    for seed in range(6):
        model = tiny(seed)
        full = greedy_continuation(model, tok, CONTEXT, 40)
        # make the character it writes third count as the newline
        nl = full[2]
        class Tok(CharTokenizer):
            def decode(self, ids, skip_special_tokens=False):
                return super().decode(ids, skip_special_tokens).replace(nl, "\n")
        t = Tok()
        full = greedy_continuation(model, t, CONTEXT, 40)
        stopped = greedy_continuation(model, t, CONTEXT, 40, stop_at_newline=True)
        shared = SharedContext(model, t, 40)
        shared.score(CONTEXT, COMPLETION)
        assert shared.generate(CONTEXT) == stopped
        assert full.startswith(stopped) and "\n" in stopped and "\n" not in stopped[:-1]
        assert first_line(stopped) == first_line(full)
        hit += len(stopped) < len(full)
    assert hit == 6


def test_first_newline_inside_a_longer_token():
    class T:
        def decode(self, ids, skip_special_tokens):
            return "".join({1: "x", 2: ")\n"}[i] for i in ids)
    assert not first_newline_reached(T(), [1, 1])
    assert first_newline_reached(T(), [1, 2])


def test_sliding_window_models_are_refused():
    model = tiny(0)
    assert supports_shared_context(model)
    model.config.use_sliding_window = True
    assert not supports_shared_context(model)
    with pytest.raises(ValueError, match="not supported"):
        SharedContext(model, CharTokenizer(), 4)


# --- scripts -----------------------------------------------------------------

def script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def result(task, cond, bits=1.0, em=True, line=".a()"):
    return {"task_id": task, "condition": cond, "em": em, "em_standard": None, "generated": line,
            "target_bits": {"bits": bits, "exact": True}, "line_bits": bits + 1,
            "relevant_packed": True, "first_relevant_rank": 1, "seconds_score": 0.1, "seconds_generate": 0.2}


def test_report_survives_a_condition_with_no_paired_none_row(capsys, tmp_path):
    """The display bug of 18 Dec 2026: means over zero pairs are None."""
    from rca.mvp import summarise

    summary = summarise([result("t1", "none"), result("t2", "bm25")])
    summary.update(rows=2, load_seconds=None, seconds_per_row_mean=0.3, peak_gpu_gib=None)
    script("run_mvp").report(summary, tmp_path)
    out = capsys.readouterr().out
    assert "no task has both a bm25 and a none row" in out


def test_compare_runs():
    compare = script("compare_runs").compare
    old = {("t1", "none"): result("t1", "none", 2.0), ("t2", "none"): result("t2", "none", 3.0),
           ("t3", "none"): result("t3", "none")}
    new = {("t1", "none"): result("t1", "none", 2.5), ("t2", "none"): result("t2", "none", 3.0, em=False, line=".b()")}
    out = compare(old, new)
    assert (out["shared_rows"], out["only_old"], out["only_new"]) == (2, 1, 0)
    assert out["different_line"] == out["different_em"] == [["t2", "none"]]
    assert out["target_bits_max_abs_diff"] == 0.5 and out["target_bits_max_at"] == ["t1", "none"]
    with pytest.raises(ValueError, match="share no rows"):
        compare(old, {("x", "none"): result("x", "none")})
