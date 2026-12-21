"""Tests for the model registry and the tokeniser comparison.

AI-written (Claude Code, 21 Dec 2026), disclosed in the AI-use log.

The fingerprint tests use a fake Hugging Face cache in a temporary folder, so
they run anywhere. The last two need the pinned tokenisers (lab machines).
"""

import json
import os
import re
from pathlib import Path

import pytest

from rca import models
from rca.models import MODELS, ModelSpec, same_tokenizer, tokenizer_fingerprint

FYP = Path(os.environ.get("FYP", "/vol/research/Noah_Dias_FYP"))


def test_every_model_is_pinned_to_a_full_commit():
    for key, spec in MODELS.items():
        assert spec.key == key
        assert re.fullmatch(r"[0-9a-f]{40}", spec.revision), key


def test_qwen_base_entry():
    spec = MODELS["qwen_base"]
    assert (spec.name, spec.revision) == ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796")


# --- fingerprints on a fake cache --------------------------------------------

TOKENIZER_JSON = json.dumps({"model": {"type": "BPE", "vocab": {"a": 0}}})
CONFIG = {"add_bos_token": False, "chat_template": "{{ x }}", "model_max_length": 32768}


@pytest.fixture
def fake_cache(tmp_path, monkeypatch):
    """Point the registry at fake models whose files live in tmp_path/<key>/."""
    def add(key, files):
        d = tmp_path / key
        d.mkdir()
        for name, text in files.items():
            (d / name).write_text(text)
        monkeypatch.setitem(MODELS, key, ModelSpec(key, f"fake/{key}", "0" * 40))

    def lookup(repo_id, filename, revision=None):
        path = tmp_path / repo_id.split("/")[1] / filename
        return str(path) if path.exists() else None

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lookup)
    return add


def files(config=CONFIG, **extra):
    return {"tokenizer.json": TOKENIZER_JSON, "tokenizer_config.json": json.dumps(config), **extra}


def test_identical_files_match_despite_chat_template_and_max_length(fake_cache):
    fake_cache("a", files())
    fake_cache("b", files({**CONFIG, "chat_template": "other", "model_max_length": 131072}))
    assert same_tokenizer("a", "b")
    fp = tokenizer_fingerprint("a")
    assert fp["vocab.json"] is None and fp["merges.txt"] is None
    assert len(fp["tokenizer.json"]) == 64


def test_a_setting_that_changes_encoding_breaks_the_match(fake_cache):
    fake_cache("a", files())
    fake_cache("b", files({**CONFIG, "add_bos_token": True}))
    assert not same_tokenizer("a", "b")


def test_different_vocabulary_breaks_the_match(fake_cache):
    fake_cache("a", files())
    fake_cache("b", {**files(), "tokenizer.json": TOKENIZER_JSON.replace('"a": 0', '"b": 0')})
    assert not same_tokenizer("a", "b")


def test_a_file_only_one_model_has_breaks_the_match(fake_cache):
    fake_cache("a", files())
    fake_cache("b", files(**{"merges.txt": "a b\n"}))
    assert not same_tokenizer("a", "b")


def test_missing_tokenizer_json_raises(fake_cache):
    fake_cache("a", {"tokenizer_config.json": json.dumps(CONFIG)})
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        tokenizer_fingerprint("a")


def test_same_key_needs_no_files(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("should not look at files")
    monkeypatch.setattr(models, "tokenizer_fingerprint", boom)
    assert same_tokenizer("qwen", "qwen")


# --- the real pinned tokenisers ----------------------------------------------

def _fingerprint_or_skip(key):
    try:
        return tokenizer_fingerprint(key)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


@pytest.mark.tokenizers
def test_qwen_base_shares_the_coder_tokeniser_and_gemma_does_not():
    base, coder, gemma = (_fingerprint_or_skip(k) for k in ("qwen_base", "qwen", "gemma"))
    assert base == coder
    assert gemma != coder


@pytest.mark.tokenizers
@pytest.mark.data
def test_qwen_base_recounts_the_pilot_prompts():
    from rca.models import load_tokenizer
    from rca.mvp import check_shared_counts

    path = FYP / "data" / "cceval" / "pilot_prompts_plain.jsonl"
    if not path.exists():
        pytest.skip(f"{path} not found")
    _fingerprint_or_skip("qwen_base")
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    check_shared_counts(rows, load_tokenizer("qwen_base"))  # raises on any difference
