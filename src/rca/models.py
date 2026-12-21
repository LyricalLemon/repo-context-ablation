"""Pinned model registry and loaders.

AI-written (Claude Code, 20 Nov 2026; Qwen2.5-7B base and the tokeniser
comparison added 21 Dec 2026), disclosed in the AI-use log.

Every model is loaded from the local Hugging Face cache only, at a pinned
revision, so a run can never silently pick up a newer checkpoint or tokeniser.
"""

import hashlib
import json
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    revision: str
    dtype: torch.dtype = torch.bfloat16


MODELS: dict[str, ModelSpec] = {
    "gemma": ModelSpec("gemma", "google/gemma-4-E4B", "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd"),
    "qwen": ModelSpec("qwen", "Qwen/Qwen2.5-Coder-7B", "0396a76181e127dfc13e5c5ec48a8cee09938b02"),
    # General-purpose base model that Qwen2.5-Coder continues pretraining from (synopsis
    # feedback, 21 Dec 2026). Its tokeniser files are byte-identical to the Coder model's.
    "qwen_base": ModelSpec("qwen_base", "Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796"),
}

# Files that define how text is encoded. vocab.json and merges.txt exist for Qwen only.
TOKENIZER_FILES = ("tokenizer.json", "vocab.json", "merges.txt", "tokenizer_config.json")
# tokenizer_config.json keys that do not change how text is encoded: the chat template
# (chat use only) and model_max_length (a warning threshold; nothing here truncates).
ENCODING_IRRELEVANT_KEYS = ("chat_template", "model_max_length")


def get_spec(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise ValueError(f"unknown model {key!r}; choose from {sorted(MODELS)}") from None


def tokenizer_fingerprint(key: str) -> dict[str, str | None]:
    """sha256 of each tokeniser file in the local cache at the pinned revision.

    tokenizer_config.json is hashed without ENCODING_IRRELEVANT_KEYS. A file the
    model does not have is None; tokenizer.json is required.
    """
    from huggingface_hub import try_to_load_from_cache

    spec = get_spec(key)
    fingerprint: dict[str, str | None] = {}
    for name in TOKENIZER_FILES:
        path = try_to_load_from_cache(spec.name, name, revision=spec.revision)
        if not isinstance(path, str):  # None (not cached) or a cached "does not exist" marker
            if name == "tokenizer.json":
                raise FileNotFoundError(f"{spec.name}@{spec.revision[:8]}: tokenizer.json is not in the local cache")
            fingerprint[name] = None
            continue
        with open(path, "rb") as fh:
            data = fh.read()
        if name == "tokenizer_config.json":
            config = json.loads(data)
            for k in ENCODING_IRRELEVANT_KEYS:
                config.pop(k, None)
            data = json.dumps(config, sort_keys=True).encode()
        fingerprint[name] = hashlib.sha256(data).hexdigest()
    return fingerprint


def same_tokenizer(a: str, b: str) -> bool:
    """True if models a and b encode text identically (same key, or identical tokeniser files)."""
    return a == b or tokenizer_fingerprint(a) == tokenizer_fingerprint(b)


def load_tokenizer(key: str):
    from transformers import AutoTokenizer

    spec = get_spec(key)
    return AutoTokenizer.from_pretrained(spec.name, revision=spec.revision, local_files_only=True)


def load_model(key: str, device: str = "cuda"):
    """Load the full model in its pinned precision, in eval mode.

    Gemma 4 resolves to Gemma4ForConditionalGeneration through
    AutoModelForCausalLM (build brief, section 4, step 2).
    """
    from transformers import AutoModelForCausalLM

    spec = get_spec(key)
    model = AutoModelForCausalLM.from_pretrained(
        spec.name,
        revision=spec.revision,
        dtype=spec.dtype,
        device_map=device,
        local_files_only=True,
    )
    return model.eval()
