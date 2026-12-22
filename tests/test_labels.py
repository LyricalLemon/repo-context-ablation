"""Tests for the syntax classes of true-line tokens (rca.labels).

AI-written (Claude Code, 22 Dec 2026), disclosed in the AI-use log.
CPU only. Expected labels were written by hand from the small repository below.
"""

import pytest

from rca.graph import RepoGraph
from rca.labels import NameClassifier, Piece, label_completion, label_token

OTHERS = {
    "pkg/core.py": ("class Base:\n    limit = 1\n\nclass Engine(Base):\n    def __init__(self, n):\n        self.n = n\n\n"
                    "    def run(self, speed, deep=False):\n        return self\n\nKINDS = []\n"),
}

SOURCE = '''\
import os
import numpy as np
from pkg import core
from pkg.core import Engine, KINDS

TOP = 3


class App(core.Base):
    colour = "red"

    def __init__(self, thing):
        self.engine = Engine(1)
        self.size = 2
        self.thing = thing

    def go(self, a, *rest, **kw):
        engine = Engine(2)
        caf\u00e9 = 1; engine.LINE
        return a
'''


def labels(line: str, target: str = "run") -> dict[str, str]:
    """{piece text: label} for `engine.` + line (texts in these tests are unique unless noted)."""
    source = SOURCE.replace("LINE", line)
    start = source.index("engine." + line) + len("engine")
    c = NameClassifier(RepoGraph(OTHERS), "app.py", source)
    pieces = label_completion(c, source, start, "." + line + "\n", target)
    assert "".join(p.text for p in pieces).replace(" ", "") == ("." + line).replace(" ", "")
    return {p.text: p.label for p in pieces}


def test_target_punctuation_and_literals():
    got = labels("run(3, 'x', True) or None  # go")
    assert got == {".": "punctuation", "run": "cross_file", "(": "punctuation", "3": "literal", ",": "punctuation",
                   "'x'": "literal", "True": "literal", ")": "punctuation", "or": "keyword", "None": "literal",
                   "# go": "comment"}


@pytest.mark.parametrize("expr, name, label", [
    ("a", "a", "local"),                       # parameter
    ("rest", "rest", "local"),                 # *args name
    ("kw", "kw", "local"),
    ("caf\u00e9", "caf\u00e9", "local"),       # ast counts bytes, tokenize characters
    ("engine", "engine", "local"),             # a variable holding a cross-file object is itself local
    ("TOP", "TOP", "local"),
    ("App", "App", "local"),
    ("self", "self", "local"),
    ("self.size", "size", "local"),            # attribute of a class of this file
    ("self.limit", "limit", "cross_file"),     # inherited from another file
    ("self.colour", "colour", "local"),
    ("Engine", "Engine", "cross_file"),
    ("KINDS", "KINDS", "cross_file"),
    ("core", "core", "cross_file"),            # a repository module
    ("core.KINDS", "KINDS", "cross_file"),
    ("engine.n", "n", "cross_file"),
    ("self.engine.n", "n", "cross_file"),
    ("engine.nothing", "nothing", "unresolved"),
    ("self.thing.n", "n", "unresolved"),       # spelled like Engine.n, but the type is unknown
    ("np", "np", "external"),
    ("np.linalg.norm", "norm", "external"),
    ("os.path.join('x').strip()", "strip", "external"),
    ("'x'.upper()", "upper", "external"),      # a method of a builtin type
    ("len", "len", "external"),
    ("mystery", "mystery", "unresolved"),
    ("[q for q in a]", "q", "local"),
    ("(lambda z: z)", "z", "local"),
])
def test_names(expr, name, label):
    assert labels(f"run({expr})")[name] == label


def test_keyword_arguments_belong_to_the_function_called():
    assert labels("run(speed=1)")["speed"] == "cross_file"
    assert labels("run(np.zeros(shape=1))")["shape"] == "external"
    assert labels("run(self.thing(width=1))")["width"] == "unresolved"
    assert labels("run(self.go(colour=1))")["colour"] == "local"


def test_f_strings_are_split_into_text_and_names():
    got = labels("run(f'n is {a} {{ok}}')")
    assert got["a"] == "local" and got["n is "] == "literal"


def test_wrong_place_is_refused():
    c = NameClassifier(RepoGraph(OTHERS), "app.py", SOURCE)
    with pytest.raises(ValueError, match="not at this place"):
        label_completion(c, SOURCE, 0, ".run()\n", "run")
    start = SOURCE.index(".LINE")
    with pytest.raises(ValueError, match="does not start with"):
        label_completion(c, SOURCE, start, ".LINE\n", "run")


# .run(x, 10)
PIECES = [Piece(0, 1, ".", "punctuation", ""), Piece(1, 4, "run", "cross_file", ""),
          Piece(4, 5, "(", "punctuation", ""), Piece(5, 6, "x", "local", ""), Piece(6, 7, ",", "punctuation", ""),
          Piece(8, 10, "10", "literal", ""), Piece(10, 11, ")", "punctuation", "")]


@pytest.mark.parametrize("start, end, want", [
    (0, 4, ("cross_file", True)),       # Qwen's ".run"
    (1, 4, ("cross_file", False)),
    (4, 6, ("local", True)),            # "(x"
    (4, 5, ("punctuation", False)),
    (7, 8, ("layout", False)),          # the space
    (7, 10, ("literal", False)),        # " 10": a leading space does not make a token mixed
    (10, 12, ("punctuation", False)),   # ")\n"
    (11, 12, ("layout", False)),
    (5, 10, ("literal", True)),         # "x, 10": two characters against one
    (-2, 4, ("cross_file", True)),      # a straddling token, on its part of the completion
])
def test_label_token(start, end, want):
    assert label_token(PIECES, start, end) == want
