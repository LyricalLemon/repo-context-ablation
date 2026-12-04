"""Tests for the definition finder (rca.symbols) and repository reading (rca.repo).

AI-written (Claude Code, 26 Nov 2026), disclosed in the AI-use log.

CPU only. Small made-up repositories check each rule; a data test checks
three real CrossCodeEval tasks whose definitions were confirmed by reading
the source.
"""

import os
from pathlib import Path

import pytest

from rca.chunking import fixed_windows
from rca.repo import read_py_files
from rca.symbols import (
    RepoSymbols, file_definitions, import_bindings, is_relevant, module_names, oracle_snippet,
    parse, resolve, task_receiver, task_target,
)


def defs(source: str, path: str = "m.py"):
    return file_definitions(path, parse(source))


def by_name(sites):
    return {(s.name, s.kind): s for s in sites}


# --- definition sites ----------------------------------------------------------

SOURCE = '''\
import os

LIMIT = 3
a, (b, *c) = 1, (2, 3, 4)


@decorator
def helper(x):
    def inner():
        pass
    return x


@dataclass
class Point:
    """A point."""
    x: int
    y: int = 0

    def __init__(self, x):
        self.x = x
        self.cache: dict = {}
        self.x += 1
        self.obj.attr = 2

    @property
    def norm(self):
        return 1

    class Meta:
        ordering = "x"


if TYPE_CHECKING:
    Alias = int
try:
    from fast import speedy
except ImportError:
    def speedy():
        pass
'''


def test_every_kind_with_zero_based_lines_and_unit_spans():
    s = by_name(defs(SOURCE))
    assert (s["LIMIT", "module_var"].line, s["LIMIT", "module_var"].end_line) == (2, 3)
    assert {"a", "b", "c"} <= {n for n, k in s if k == "module_var"}
    helper = s["helper", "function"]
    assert (helper.line, helper.start_line, helper.end_line) == (7, 6, 11)  # decorator included
    point = s["Point", "class"]
    assert (point.line, point.start_line, point.owner) == (14, 13, None)
    assert s["x", "class_attr"].owner == "Point" and s["x", "class_attr"].line == 16
    assert s["y", "class_attr"].line == 17
    assert s["__init__", "method"].line == 19
    norm = s["norm", "method"]
    assert (norm.line, norm.start_line) == (26, 25)
    assert s["Meta", "class"].owner == "Point"
    assert s["ordering", "class_attr"].owner == "Point.Meta"
    assert s["Alias", "module_var"].line == 34
    assert s["speedy", "function"].line == 38


def test_self_attributes_take_the_method_as_their_unit():
    sites = defs(SOURCE)
    xs = [t for t in sites if t.name == "x" and t.kind == "self_attr"]
    assert [t.line for t in xs] == [20]          # `self.x += 1` is not a definition
    init = by_name(sites)["__init__", "method"]
    assert (xs[0].start_line, xs[0].end_line) == (init.start_line, init.end_line)
    assert by_name(sites)["cache", "self_attr"].line == 21
    assert not any(t.name in ("attr", "obj") for t in sites)  # self.obj.attr defines neither


def test_nested_functions_and_imports_are_not_definitions():
    names = {t.name for t in defs(SOURCE)}
    assert "inner" not in names
    assert "os" not in names


def test_class_header_includes_decorators_and_skips_the_docstring():
    x = by_name(defs(SOURCE))["x", "class_attr"]
    assert x.header == ((13, 15),)               # "@dataclass" and "class Point:"
    ordering = by_name(defs(SOURCE))["ordering", "class_attr"]
    assert ordering.header == ((13, 15), (29, 30))


def test_one_line_class_header_is_the_line_itself():
    s = by_name(defs("class A: x = 1\n"))
    assert s["x", "class_attr"].header == ((0, 1),)


# --- receivers, targets and imports ---------------------------------------------

@pytest.mark.parametrize("prompt, expected", [
    ("x = generator.", ("generator", "name")),
    ("    self.", ("self", "self")),
    ("    self.history.", ("self.history", "self")),
    ("os.path.join(registry.", ("registry", "name")),
    ("a = pkg.mod.", ("pkg.mod", "dotted")),
    ("x = foo().", (None, "expression")),
    ("x = items[0].", (None, "expression")),
    ("x = foo", (None, "none")),
])
def test_task_receiver(prompt, expected):
    assert task_receiver(prompt) == expected


def test_task_target():
    assert task_target("sequence_actual[:, -1])") == "sequence_actual"
    assert task_target("ZERO.data))") == "ZERO"
    assert task_target("(x)") is None


def test_module_names_cover_src_layouts_and_packages():
    mods = module_names(["src/pkg/__init__.py", "src/pkg/mod.py", "tools.py"])
    assert {"src.pkg", "pkg", "pkg.mod", "mod", "src.pkg.mod", "tools"} <= mods
    assert "__init__" not in {m.split(".")[-1] for m in mods}


def test_import_bindings_split_internal_and_external():
    tree = parse(
        "import numpy as np\nimport os.path\nimport pkg.mod as pm\n"
        "from pkg import thing\nfrom torch import nn\nfrom . import sibling\nfrom .x import y\n"
        "try:\n    from pkg import fast\nexcept ImportError:\n    from slowlib import fast\n"
    )
    internal, external = import_bindings(tree, module_names(["pkg/__init__.py", "pkg/mod.py"]))
    assert {"pm", "thing", "sibling", "y", "fast"} <= internal
    assert {"np", "os", "nn", "fast"} <= external
    assert "thing" not in external


# --- resolution -----------------------------------------------------------------

REPO = {
    "pkg/__init__.py": "from .gen import Generator\n",
    "pkg/gen.py": (
        "class Generator:\n"
        "    sequence: list\n"
        "    def __init__(self):\n"
        "        self.sequence = []\n"
        "    def reset(self):\n"
        "        self.sequence = []\n"
    ),
    "pkg/a.py": "def run():\n    pass\nclass A:\n    def forward(self):\n        pass\n",
    "pkg/b.py": "def run():\n    pass\n",
    "pkg/c.py": (
        "class C:\n    def forward(self):\n        pass\n"
        "class D:\n    def forward(self):\n        pass\n"
        "def flip(x):\n    return x\n"
    ),
    "pkg/broken.py": "def oops(:\n",
    "main.py": "import numpy as np\nimport pkg\nfrom pkg import gen, c\n\ndef local_only():\n    pass\n",
}


@pytest.fixture(scope="module")
def symbols():
    return RepoSymbols.from_files(REPO)


@pytest.mark.parametrize("prompt, groundtruth, status", [
    ("g = gen.", "Generator()", "unique"),
    ("x = generator.", "sequence[0]", "unique"),
    ("x = obj.", "run()", "ambiguous_files"),
    ("x = model.", "forward()", "ambiguous_files"),
    ("y = np.", "flip(x)", "external_receiver"),
    ("y = c.", "flip(x)", "unique"),
    # module-level definitions are reachable only through an imported module
    ("y = tensor.", "flip(x)", "receiver_mismatch"),
    ("y = self.", "flip(x)", "receiver_mismatch"),
    ("y = make().", "flip(x)", "receiver_mismatch"),
    ("x = gen.thing.", "Generator()", "unique"),
    # members are reachable from any receiver
    ("x = make().", "sequence", "unique"),
    ("x = self.", "local_only()", "in_current_file"),
    ("x = obj.", "missing()", "not_found"),
    ("x = obj.", "(1)", "no_target"),
])
def test_resolve_statuses(symbols, prompt, groundtruth, status):
    assert resolve(symbols, "main.py", prompt, groundtruth).status == status


def test_ambiguous_owner_within_one_file():
    sym = RepoSymbols.from_files({k: v for k, v in REPO.items() if k != "pkg/a.py"})
    assert resolve(sym, "main.py", "x = m.", "forward()").status == "ambiguous_owner"


def test_unparsable_files_are_listed_and_block_their_own_tasks(symbols):
    assert symbols.unparsable == ["pkg/broken.py"]
    assert resolve(symbols, "pkg/broken.py", "x = gen.", "Generator()").status == "current_file_unparsable"


def test_one_owner_with_several_sites_is_unique_and_primary_is_first(symbols):
    res = resolve(symbols, "main.py", "x = generator.", "sequence[0]")
    assert res.status == "unique"
    assert [(s.kind, s.line) for s in res.sites] == [("class_attr", 1), ("self_attr", 3), ("self_attr", 5)]
    assert (res.primary.kind, res.primary.line, res.kind) == ("class_attr", 1, "class_attr")


def test_re_export_resolves_to_the_original_definition(symbols):
    res = resolve(symbols, "main.py", "g = pkg.", "Generator()")
    assert res.status == "unique" and res.primary.file == "pkg/gen.py"


def test_resolution_serialises(symbols):
    d = resolve(symbols, "main.py", "g = gen.", "Generator()").to_dict()
    assert d["status"] == "unique" and d["primary"]["file"] == "pkg/gen.py" and d["kind"] == "class"


# --- oracle text and relevance ----------------------------------------------------

def test_oracle_snippet_for_a_member_keeps_the_class_header_and_indentation():
    files = {"m.py": SOURCE}
    s = by_name(defs(SOURCE))
    path, text = oracle_snippet(s["norm", "method"], files)
    assert path == "m.py"
    assert text == "@dataclass\nclass Point:\n    @property\n    def norm(self):\n        return 1\n"
    _, field = oracle_snippet(s["y", "class_attr"], files)
    assert field == "@dataclass\nclass Point:\n    y: int = 0\n"


def test_oracle_snippet_for_a_function_and_a_self_attribute():
    files = {"m.py": SOURCE}
    s = by_name(defs(SOURCE))
    _, fn = oracle_snippet(s["helper", "function"], files)
    assert fn.startswith("@decorator\ndef helper(x):\n") and fn.endswith("    return x\n")
    _, attr = oracle_snippet(s["cache", "self_attr"], files)
    assert attr.startswith("@dataclass\nclass Point:\n    def __init__(self, x):\n")
    assert "self.cache: dict = {}" in attr


def test_oracle_snippet_adds_a_final_newline():
    files = {"m.py": "X = 1"}
    _, text = oracle_snippet(defs("X = 1")[0], files)
    assert text == "X = 1\n"


def test_is_relevant_on_fixed_windows():
    # 37 lines, `def target` on line 25: windows 0-20, 10-30, 20-37; the same
    # text in another file does not count.
    filler = "".join(f"x{i} = {i}\n" for i in range(25))
    source = filler + "def target():\n    pass\n" + "".join(f"y{i} = {i}\n" for i in range(10))
    files = {"m.py": source, "other.py": source}
    site = [s for s in defs(source) if s.name == "target"]
    assert site[0].line == 25
    chunks = fixed_windows(files, window=20, stride=10)
    relevant = [c.id for c in chunks if is_relevant(c, site)]
    assert relevant == ["m.py:10-30", "m.py:20-37"]


# --- reading a repository ----------------------------------------------------------

def test_read_py_files_skips_directories_links_and_bad_utf8(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "ok.py").write_text("x = 1\r\ny = 2\r\n", newline="")
    (tmp_path / "pkg" / "dir.py").mkdir()
    (tmp_path / "bad.py").write_bytes(b"x = '\xff'\n")
    (tmp_path / "link.py").symlink_to(tmp_path / "pkg" / "ok.py")
    (tmp_path / "notes.txt").write_text("not python")
    repo = read_py_files(tmp_path)
    assert repo.files == {"pkg/ok.py": "x = 1\ny = 2\n"}
    assert repo.undecodable == ["bad.py"]
    assert sorted(repo.not_regular) == ["link.py", "pkg/dir.py"]


# --- real CrossCodeEval tasks (definitions checked by reading the source) ------------

CCEVAL = Path(os.environ.get("FYP", "/vol/research/Noah_Dias_FYP")) / "data" / "cceval"
BENCH = Path(os.environ.get("FYP", "/vol/research/Noah_Dias_FYP")) / "benchmarks" / "cceval"


@pytest.fixture(scope="module")
def cceval_tasks():
    if not (CCEVAL / "repos").is_dir() or not BENCH.is_dir():
        pytest.skip("fetched CrossCodeEval repositories not available")
    from rca.data.cceval import load_tasks

    return {t.task_id: t for t in load_tasks(BENCH / "python" / "line_completion.jsonl")}


def _resolve_real(tasks, task_id):
    t = tasks[task_id]
    repo = read_py_files(CCEVAL / "repos" / t.repo_id)
    return resolve(RepoSymbols.from_files(repo.files), t.file, t.prompt, t.groundtruth)


@pytest.mark.data
def test_real_plain_match(cceval_tasks):
    # exllama example_ws.py: `generator.sequence_actual`; generator.py line 27 declares it
    res = _resolve_real(cceval_tasks, "project_cc_python/62")
    assert res.status == "unique"
    assert (res.primary.file, res.primary.line, res.primary.kind) == ("generator.py", 26, "class_attr")


@pytest.mark.data
def test_real_re_export(cceval_tasks):
    # LLaMPPL: `llp.Transformer`, re-exported by llamppl/__init__.py
    res = _resolve_real(cceval_tasks, "project_cc_python/567")
    assert res.status == "unique"
    assert res.primary.file == "llamppl/distributions/transformer.py" and res.kind == "class"


@pytest.mark.data
def test_real_external_receiver(cceval_tasks):
    # bump-my-version: `glob.glob` is the standard library, though FileConfig has a field `glob`
    res = _resolve_real(cceval_tasks, "project_cc_python/8114")
    assert res.status == "external_receiver"
    assert any(s.name == "glob" for s in res.sites)
