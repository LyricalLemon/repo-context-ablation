"""Tests for the symbol graph (rca.graph) and the two main-study conditions.

AI-written (Claude Code, 22 Dec 2026), disclosed in the AI-use log.

CPU only. A small repository written for the purpose, with one stub tokeniser
that counts words, so units and budgets can be checked by hand.
"""

import dataclasses
import inspect

import pytest

from rca.chunking import Chunk, fixed_windows, split_lines
from rca.conditions import Config, build_task_prompts, mentions, pick_usage
from rca.data.cceval import Task
from rca.graph import (
    RepoGraph,
    Unit,
    chunks_beside,
    cut_ranges,
    expand,
    holds_definition,
    merge_ranges,
    pack_beside,
    pack_graph,
    parse_prefix,
    range_text,
    read_window,
)
from rca.packer import count_tokens
from rca.prompt import render_snippets
from rca.symbols import RepoSymbols, resolve


class WordTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}


W = WordTokenizer()

REPO = {
    "pkg/__init__.py": "from .core import Engine\nfrom .helpers import *\n",
    "pkg/core.py": (
        "from .base import Base\n"
        "from . import helpers\n"
        "\n"
        "class Engine(Base):\n"
        "    '''Runs things.'''\n"
        "    LIMIT = 3\n"
        "\n"
        "    def __init__(self, n):\n"
        "        self.n = n\n"
        "        self.pump = helpers.Pump()\n"
        "\n"
        "    @classmethod\n"
        "    def default(cls):\n"
        "        return cls(1)\n"
        "\n"
        "    def start(self, fast=False):\n"
        "        return self.n\n"
    ),
    "pkg/base.py": "class Base:\n    def stop(self):\n        return 0\n",
    "pkg/helpers.py": (
        "RATE = 5\n"
        "\n"
        "class Pump:\n"
        "    def flow(self):\n"
        "        return RATE\n"
        "\n"
        "def make_pump(size) -> 'Pump':\n"
        "    return Pump()\n"
        "\n"
        "def untyped():\n"
        "    return Pump()\n"
        "\n"
        "shared = Pump()\n"
    ),
}


def reach(text: str, files=REPO, path="main.py", outline_over=10_000, window=None):
    """(name, via) of the units found from `text`, the file up to the cursor."""
    e = expand(RepoGraph(files), path, text, text if window is None else window, W, outline_over)
    return [(u.name, u.via) for u in e.units]


# --- the text before the cursor ----------------------------------------------

@pytest.mark.parametrize("text, receiver, called, others", [
    ("return util", "util", False, ("return",)),
    ("y = self.model.net", "self.model.net", False, ("y",)),
    ("a = b\nfoo(x, y)", "foo", True, ("y", "x", "b", "a")),
    ("m.make(f(x), 1)", "m.make", True, ("x", "f")),
    ("rows[0]", None, False, ("rows",)),
    ("(a + b)", None, False, ("b", "a")),
    ("1.5 + z", "z", False, ()),
    ("", None, False, ()),
])
def test_read_window(text, receiver, called, others):
    w = read_window(text)
    assert (w.receiver, w.called, w.others) == (receiver, called, others)


@pytest.mark.parametrize("text, dropped", [
    ("import a\nx = a", 0),
    ("def f(x):\n    if x:\n        y = x", 0),
    ("def f(x):", 0),                                   # an empty body is completed
    ("def f(x):\n    return g(x,\n        x", 2),       # an unfinished call is dropped
    ("try:\n    x = 1\n    y = x", 0),                  # an open try is closed
    ("def f():\n    try:\n        with a as b:\n            c = b", 0),
    ("class A:\n    def f(self):\n        try:\n            x = 1\n        except E:\n            y = x", 0),
])
def test_parse_prefix(text, dropped):
    tree, n = parse_prefix(text)
    assert tree is not None and n == dropped


def test_parse_prefix_gives_up():
    assert parse_prefix("x = = 1\n" + "y = 1\n" * 10, max_dropped=5) == (None, 0)


# --- what is followed --------------------------------------------------------

@pytest.mark.parametrize("text, first", [
    ("from pkg.core import Engine\nEngine", ("Engine", "receiver")),
    ("from pkg.core import Engine as E\nE", ("Engine", "receiver")),
    ("from pkg import Engine\nEngine", ("Engine", "receiver")),                  # re-export
    ("from pkg import make_pump\nmake_pump", ("make_pump", "receiver")),         # star re-export
    ("import pkg.helpers\npkg.helpers", ("pkg/helpers.py", "receiver")),         # module as receiver
    ("import pkg.helpers as h\nh", ("pkg/helpers.py", "receiver")),
    ("from pkg import helpers\nhelpers", ("pkg/helpers.py", "receiver")),
    ("from pkg.core import Engine\ne = Engine(2)\ne", ("Engine", "receiver")),   # x = Foo()
    ("from pkg.core import Engine\ndef f(e: Engine):\n    e", ("Engine", "receiver")),
    ("from pkg.core import Engine\ndef f(e: 'Engine | None'):\n    e", ("Engine", "receiver")),
    ("from pkg.core import Engine\nwith Engine(1) as e:\n    e", ("Engine", "receiver")),
    ("from pkg.core import Engine\nEngine(1)", ("Engine", "receiver")),          # Foo(). 
    ("from pkg.core import Engine\ne = Engine.default()\ne", ("Engine", "receiver")),  # classmethod
    ("from pkg.core import Engine\ne = Engine(1)\ne.pump", ("Pump", "receiver")),      # self.x = Foo() elsewhere
    ("from pkg.helpers import make_pump\np = make_pump(1)\np", ("Pump", "receiver")),  # return annotation
    ("from pkg.helpers import make_pump\nmake_pump(1)", ("Pump", "receiver")),
    ("from pkg.helpers import shared\nshared", ("Pump", "receiver")),            # the class before the assignment
    ("from pkg.core import Engine\nclass M:\n    def __init__(self):\n        self.e = Engine(1)\n"
     "    def go(self):\n        self.e", ("Engine", "receiver")),               # self.x = Foo() in this file
    ("from pkg.base import Base\nclass M(Base):\n    def go(self):\n        self", ("Base", "base")),
    ("from pkg.base import Base\nclass M(Base):\n    pass\nm = M()\nm", ("Base", "base")),
])
def test_receiver_comes_first(text, first):
    assert reach(text)[0] == first


def test_bases_follow_their_class_and_other_names_follow_the_receiver():
    text = "from pkg.core import Engine\nfrom pkg.helpers import make_pump, RATE\ne = Engine(RATE)\np = make_pump(1)\ne"
    assert reach(text) == [("Engine", "receiver"), ("Base", "base"), ("make_pump", "name"), ("Pump", "name"),
                           ("RATE", "name")]


@pytest.mark.parametrize("text", [
    "import numpy as np\nnp",                             # outside the repository
    "u = unknown()\nu",
    "Engine",                                             # spelled like a repository class, never imported
    "class Engine:\n    pass\nEngine",                    # defined in this file: already visible
    "from pkg.core import Engine\ndef f(Engine):\n    Engine",  # a parameter hides the import
])
def test_unresolved_names_are_left_out(text):
    assert reach(text) == []


def test_modules_are_offered_for_the_receiver_only():
    names = reach("from pkg import helpers\nx = helpers.make_pump(1)\ny")
    assert ("make_pump", "name") in names and not any(n.endswith(".py") for n, _ in names)


def test_only_names_in_the_window_start_a_walk_but_imports_are_read_from_the_whole_prefix():
    text = "from pkg.core import Engine\nfrom pkg.helpers import RATE\ne = Engine(1)\ne"
    assert reach(text, window="e") == [("Engine", "receiver"), ("Base", "base")]
    with pytest.raises(ValueError, match="end of the prefix"):
        reach(text, window="something else")


def test_relative_and_nearest_module():
    files = {**REPO, "app/util.py": "def near(): pass\n", "other/util.py": "def far(): pass\n"}
    g = RepoGraph(files)
    assert g.find_module("util", 0, "app/main.py") == "app/util.py"    # beside the importer
    assert g.find_module("util", 0, "other/main.py") == "other/util.py"
    assert g.find_module("pkg.core", 0, "app/main.py") == "pkg/core.py"
    assert g.find_module("core", 1, "pkg/x.py") == "pkg/core.py"
    assert g.find_module("pkg.core", 2, "app/x.py") == "pkg/core.py"
    assert g.find_module("", 1, "pkg/x.py") == "pkg/__init__.py"
    assert g.find_module("core", 5, "pkg/x.py") is None
    assert g.find_module("numpy", 0, "pkg/x.py") is None


def test_import_cycles_end():
    files = {"a.py": "from b import x\nclass A(B): pass\n", "b.py": "from a import x\n",
             "c.py": "from d import D\nclass C(D): pass\n", "d.py": "from c import C\nclass D(C): pass\n"}
    assert reach("from a import x\nx", files) == []
    assert reach("from c import C\nC", files) == [("C", "receiver"), ("D", "base")]


def test_unparsable_files_are_skipped():
    assert reach("from bad import f\nf", {**REPO, "bad.py": "def f(:\n"}) == []


# --- no access to the answer ---------------------------------------------------

def test_expand_takes_no_target_and_refuses_the_current_file():
    assert list(inspect.signature(expand).parameters) == \
        ["graph", "current_path", "prefix", "window", "tokenizer", "outline_over"]
    with pytest.raises(ValueError, match="contains the answer"):
        expand(RepoGraph(REPO), "pkg/core.py", "x", "x", W, 100)


# --- units ---------------------------------------------------------------------

def shown_text(unit, files=REPO):
    return range_text(split_lines(files[unit.file]), unit.ranges)


def test_long_class_becomes_an_outline_of_its_own_lines():
    g = RepoGraph(REPO)
    text = "from pkg.core import Engine\nEngine"
    whole = expand(g, "main.py", text, text, W, 1000).units[0]
    short = expand(g, "main.py", text, text, W, 20).units[0]
    assert not whole.outline and shown_text(whole) == REPO["pkg/core.py"].split("helpers\n\n", 1)[1]
    assert short.outline and shown_text(short) == (
        "class Engine(Base):\n    LIMIT = 3\n    def __init__(self, n):\n        self.n = n\n"
        "        self.pump = helpers.Pump()\n    @classmethod\n    def default(cls):\n"
        "    def start(self, fast=False):\n")


def test_module_outline_and_long_function():
    g = RepoGraph({**REPO, "big.py": "def f(x):\n" + "    x = x + 1\n" * 50})
    m = expand(g, "main.py", "from pkg import helpers\nhelpers", "helpers", W, 20).units[0]
    assert m.outline and shown_text(m) == ("RATE = 5\nclass Pump:\n    def flow(self):\n"
                                           "def make_pump(size) -> 'Pump':\ndef untyped():\nshared = Pump()\n")
    f = expand(g, "main.py", "from big import f\nf", "f", W, 20).units[0]
    assert f.outline and f.ranges[0][0] == 0
    assert count_tokens(W, render_snippets([("big.py", range_text(g.lines["big.py"], f.ranges))])) <= 20


def test_method_unit_keeps_its_class_header():
    text = "from pkg.core import Engine\ne = Engine(1)\ne.start(1)"
    u = expand(RepoGraph(REPO), "main.py", text, text, W, 1000).units[0]
    assert u.name == "Engine.start"
    assert shown_text(u) == "class Engine(Base):\n    def start(self, fast=False):\n        return self.n\n" or \
        shown_text(u).startswith("class Engine(Base):\n")


def test_ranges():
    assert merge_ranges([(5, 7), (0, 2), (2, 3), (6, 9), (4, 4)]) == ((0, 3), (5, 9))
    assert cut_ranges(((0, 3), (5, 9)), 4) == ((0, 3), (5, 6))
    assert cut_ranges(((0, 3), (5, 9)), 0) == ()


# --- packing beside BM25 ---------------------------------------------------------

FILES = {"a.py": "".join(f"a{i} x\n" for i in range(60)), "b.py": "".join(f"b{i} x\n" for i in range(40))}


def unit(file, *ranges, name="u"):
    return Unit(file, name, "class", "receiver", tuple(ranges), False)


def test_pack_graph_merges_a_file_and_puts_the_best_last():
    g = RepoGraph(FILES)
    p = pack_graph(W, [unit("a.py", (10, 12)), unit("b.py", (0, 2)), unit("a.py", (11, 14))], g, 100)
    assert [f for f, _ in p.snippets] == ["b.py", "a.py"]
    assert p.shown == {"a.py": ((10, 14),), "b.py": ((0, 2),)}
    assert p.tokens == 2 * 6 + 3 * 2 == count_tokens(W, render_snippets(p.snippets))


def test_pack_graph_cuts_the_unit_that_does_not_fit():
    g = RepoGraph(FILES)
    p = pack_graph(W, [unit("a.py", (0, 60))], g, 83)
    assert p.shown["a.py"] == ((0, 40),) and p.tokens == 83
    assert p.units[0].ranges == ((0, 40),)  # what is recorded is what is shown
    assert pack_graph(W, [], g, 100).snippets == []


def test_no_line_is_shown_twice_beside_the_graph():
    g = RepoGraph(FILES)
    p = pack_graph(W, [unit("a.py", (5, 8), (25, 40))], g, 200)
    ranked = [Chunk("a.py", 0, 20, "".join(g.lines["a.py"][0:20])),
              Chunk("a.py", 27, 38, "".join(g.lines["a.py"][27:38])),   # wholly shown
              Chunk("a.py", 38, 42, "".join(g.lines["a.py"][38:42])),   # two lines left: too few
              Chunk("b.py", 0, 20, "".join(g.lines["b.py"][0:20]))]
    rest = chunks_beside(ranked, p, FILES)
    assert [c.id for c in rest] == ["a.py:0-5", "a.py:8-20", "b.py:0-20"]
    assert all(c.text == "".join(split_lines(FILES[c.file])[c.start_line:c.end_line]) for c in rest)
    for budget in (60, 100, 150, 400):
        b = pack_beside(W, ranked, FILES, p, budget)
        block = render_snippets(b.snippets + p.snippets)
        assert count_tokens(W, block) <= budget
        code = [x for x in block.splitlines() if x and not x.startswith("#")]
        assert len(code) == len(set(code))


# --- the two conditions ------------------------------------------------------------

def study_repo():
    files = dict(REPO)
    files["pkg/user.py"] = "".join(f"value_{i} = {i}\n" for i in range(40)) + "engine.start(fast=True)\n"
    for j in range(4):
        files[f"pkg/filler{j}.py"] = "".join(f"other_{j}_{i} = engine_{i}\n" for i in range(60))
    files["main.py"] = "from pkg import Engine\n\nengine = Engine(1)\nengine.start(1)\nprint('SECRET')\n"
    return files


def study_task(files, groundtruth="start(1)"):
    prompt = "from pkg import Engine\n\nengine = Engine(1)\nengine."
    task = Task("t/1", "r", "main.py", 0, prompt, groundtruth)
    res = resolve(RepoSymbols.from_files(files), "main.py", prompt, "start(1)")
    assert res.status == "unique"
    return task, res.to_dict()


MAIN = ("none", "random", "bm25", "bm25_graph", "usage", "oracle")


def test_bm25_graph_shares_the_budget_and_sits_next_to_the_cursor():
    files = study_repo()
    task, row = study_task(files)
    rows = build_task_prompts(task, row, files, W, Config(budget=200, graph_budget=100, prefix_budget=100),
                              conditions=MAIN)
    by = {r["condition"]: r for r in rows}
    assert tuple(by) == MAIN
    g = by["bm25_graph"]
    assert g["graph_tokens"] <= 100 and by["bm25"]["retrieved_tokens"] <= 200 and g["retrieved_tokens"] <= 200
    assert g["graph_holds_definition"] and g["relevant_packed"] and g["target_in_retrieved"]
    assert [u["name"] for u in g["graph_units"]] == ["Engine", "Base"]
    block = g["context"][:g["retrieved_chars"]]
    assert block.rstrip().endswith("return self.n") and g["chunks"]
    assert "SECRET" not in g["context"]
    assert "graph_units" not in by["bm25"]


def test_bm25_graph_does_not_depend_on_the_answer():
    files = study_repo()
    task, row = study_task(files)
    cfg = Config(budget=200, graph_budget=100)
    build = lambda t, f: build_task_prompts(t, row, f, W, cfg, conditions=("bm25_graph",))[0]
    other = dataclasses.replace(task, groundtruth="zzz()")
    assert build(task, files)["context"] == build(other, {**files, "main.py": "broken((("})["context"]


def test_usage_shows_the_name_and_not_the_definition():
    files = study_repo()
    task, row = study_task(files)
    r = {x["condition"]: x for x in build_task_prompts(task, row, files, W, Config(budget=200), conditions=MAIN)}["usage"]
    block = r["context"][:r["retrieved_chars"]]
    assert r["target_in_retrieved"] and not r["relevant_packed"] and len(r["chunks"]) == 1
    assert r["chunks"][0].startswith("pkg/user.py:") and "def start" not in block
    files.pop("pkg/user.py")
    rows = build_task_prompts(task, row, files, W, Config(budget=200), conditions=MAIN)
    assert [x["condition"] for x in rows] == [c for c in MAIN if c != "usage"]  # no usage anywhere: no row


def test_pick_usage_skips_any_part_of_the_definition():
    files = {"d.py": "def go(n):\n" + "    n = n\n" * 25 + "    return go(n)\n", "u.py": "x = 1\ngo(3)\n"}
    sites = RepoSymbols.from_files(files).lookup("go")
    chunks = fixed_windows(files)
    assert any(mentions("go", c.text) and c.start_line == 10 for c in chunks)  # the recursive call
    c = pick_usage(chunks, chunks, files, "go", sites, W, 100)
    assert c.id == "u.py:0-2"
    assert pick_usage([], chunks, files, "go", sites, W, 100).id == "u.py:0-2"  # BM25 ranked nothing
    assert pick_usage(chunks, chunks, files, "go", sites, W, 3) is None        # over budget


def test_holds_definition():
    files = {"d.py": "x = 1\n\ndef go(n):\n    return n\n"}
    sites = RepoSymbols.from_files(files).lookup("go")
    assert holds_definition(unit("d.py", (0, 1), (2, 3)), sites)
    assert not holds_definition(unit("d.py", (0, 2)), sites)
    assert not holds_definition(unit("e.py", (0, 9)), sites)
