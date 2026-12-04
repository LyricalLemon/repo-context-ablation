"""Where a task's target name is defined: a static definition finder.

AI-written (Claude Code, 26 Nov 2026), disclosed in the AI-use log.

CrossCodeEval does not say where the definition a task needs lives. Every
Python prompt ends with "receiver." and the ground truth starts with the
attribute name, so the target is the first identifier of the ground truth.
This module finds where that name is defined in the repository, decides
whether the answer can be trusted, and gives the two things the MVP needs:

* the oracle text, the definition handed to the model (oracle_snippet);
* which retrieved chunks count as holding the definition, for recall@k and
  MRR (is_relevant).

It is the first part of the symbol graph (definition sites only); import and
call edges for graph expansion are added later behind the same interface.

What counts as a definition
---------------------------
Indexed with the standard library's `ast`:

    function     top-level def (also inside top-level if/try blocks)
    class        class statement, at any depth inside classes
    method       def directly in a class body
    class_attr   assignment in a class body (enum members, dataclass fields)
    module_var   top-level assignment, including tuple unpacking
    self_attr    `self.x = ...` or `self.x: T = ...` inside a method

Not indexed: functions nested in functions (not reachable as attributes),
augmented assignment (`+=` assumes an earlier definition), and imports
(re-exports are not definitions; matching by name already finds the
original, as with `llp.Transformer` defined in llamppl/distributions/).

Each site has a line (the def/class keyword, or the assignment's first line)
and a unit span: the whole def or class with its decorators, the assignment
statement, or for self_attr the method that assigns it. Lines are 0-based
with exclusive ends, like rca.chunking.Chunk.

Resolution (decisions of 26 Nov 2026)
-------------------------------------
Statuses, checked in this order; only "unique" tasks feed the MVP:

    no_target                the ground truth does not start with an identifier
    current_file_unparsable  the task's own file does not parse
    external_receiver        the receiver's root name is bound only by imports
                             that do not resolve to a repository module
                             (`np.flip`, `glob.glob`)
    in_current_file          the name is defined in the task's own file
    not_found                defined nowhere else (external libraries,
                             inherited members, dynamic attributes)
    ambiguous_files          defined in two or more other files
    ambiguous_owner          one file, but under two or more owners (classes)
    receiver_mismatch        the definition is module-level (function, top-level
                             class, module variable), but the receiver is not a
                             name bound by a repository import, so it cannot be
                             the module that holds it (`c.data` on a tensor
                             matching `data = ...` in a test file)
    unique                   one owner in one other file, reachable from the receiver

One owner may have several sites (self.x set in __init__ and in reset, a
property getter and setter). They all count for relevance; the first in
source order is the primary site and gives the oracle text.
"""

import ast
import re
import warnings
from dataclasses import asdict, dataclass, field

from rca.chunking import Chunk, split_lines

KINDS = ("function", "class", "method", "class_attr", "module_var", "self_attr")
STATUSES = ("no_target", "current_file_unparsable", "external_receiver", "in_current_file",
            "not_found", "ambiguous_files", "ambiguous_owner", "receiver_mismatch", "unique")


@dataclass(frozen=True)
class DefSite:
    name: str
    kind: str
    file: str
    line: int                 # 0-based line of the defining statement
    start_line: int           # 0-based start of the definition unit, decorators included
    end_line: int             # 0-based, exclusive
    owner: str | None         # enclosing class, qualified ("Outer.Inner"); None at module level
    header: tuple[tuple[int, int], ...] = ()  # enclosing class headers [start, end), outermost first

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DefSite":
        """Inverse of to_dict, for sites read back from JSON (lists become tuples)."""
        return cls(**{**d, "header": tuple(tuple(span) for span in d["header"])})


# ---------------------------------------------------------------- one file

def _unit_span(node: ast.AST) -> tuple[int, int]:
    """0-based [start, end) of a statement, decorators included."""
    decorators = getattr(node, "decorator_list", [])
    start = min([d.lineno for d in decorators] + [node.lineno]) - 1
    return start, node.end_lineno


def _class_header(node: ast.ClassDef) -> tuple[int, int]:
    """Decorators and the `class ...:` line(s), up to the first body statement.

    A docstring is left out. For a one-line class (`class A: pass`) the
    header is that line.
    """
    start, _ = _unit_span(node)
    first_body = _unit_span(node.body[0])[0]
    return start, max(first_body, node.lineno)


def _assign_targets(node: ast.AST) -> list[ast.AST]:
    return node.targets if isinstance(node, ast.Assign) else [node.target]


def _visit(body: list[ast.stmt], file: str, owner: str | None,
           header: tuple[tuple[int, int], ...], out: list[DefSite]) -> None:
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start, end = _unit_span(node)
            out.append(DefSite(node.name, "method" if owner else "function", file,
                               node.lineno - 1, start, end, owner, header))
            if owner is not None:
                for sub in ast.walk(node):
                    if not isinstance(sub, (ast.Assign, ast.AnnAssign)):
                        continue
                    for target in _assign_targets(sub):
                        for e in ast.walk(target):
                            if (isinstance(e, ast.Attribute) and isinstance(e.ctx, ast.Store)
                                    and isinstance(e.value, ast.Name) and e.value.id == "self"):
                                out.append(DefSite(e.attr, "self_attr", file, sub.lineno - 1,
                                                   start, end, owner, header))
        elif isinstance(node, ast.ClassDef):
            start, end = _unit_span(node)
            out.append(DefSite(node.name, "class", file, node.lineno - 1, start, end, owner, header))
            inner = f"{owner}.{node.name}" if owner else node.name
            _visit(node.body, file, inner, header + (_class_header(node),), out)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in _assign_targets(node):
                for e in ast.walk(target):
                    if isinstance(e, ast.Name) and isinstance(e.ctx, ast.Store):
                        out.append(DefSite(e.id, "class_attr" if owner else "module_var", file,
                                           node.lineno - 1, node.lineno - 1, node.end_lineno,
                                           owner, header))
        elif isinstance(node, (ast.If, ast.Try, ast.TryStar)):
            blocks = [node.body, node.orelse, getattr(node, "finalbody", [])]
            blocks += [h.body for h in getattr(node, "handlers", [])]
            for block in blocks:
                _visit(block, file, owner, header, out)


def parse(source: str) -> ast.Module:
    """ast.parse, with the SyntaxWarnings that repository code triggers
    (invalid escape sequences) silenced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source)


def file_definitions(path: str, tree: ast.Module) -> list[DefSite]:
    out: list[DefSite] = []
    _visit(tree.body, path, None, (), out)
    return out


# ---------------------------------------------------------------- imports

def module_names(paths) -> frozenset[str]:
    """Every dotted name a repository file or folder could be imported as.

    For src/pkg/mod.py that is every run of consecutive parts of
    src.pkg.mod (src, src.pkg, pkg, pkg.mod, mod, ...), so src/ layouts and
    scripts that put a subfolder on sys.path still count as internal. This
    errs towards "internal", which only keeps tasks in; it never makes a
    repository import look external.
    """
    out = set()
    for p in paths:
        parts = p[:-3].split("/") if p.endswith(".py") else p.split("/")
        if parts[-1] == "__init__":
            parts = parts[:-1]
        for i in range(len(parts)):
            for j in range(i + 1, len(parts) + 1):
                out.add(".".join(parts[i:j]))
    return frozenset(out)


def import_bindings(tree: ast.Module, modules: frozenset[str]) -> tuple[set[str], set[str]]:
    """Local names bound by imports anywhere in a file: (internal, external).

    Relative imports are internal. A name bound both ways (try: from .x
    import y / except: from z import y) is in both sets.
    """
    internal, external = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                local = a.asname or a.name.split(".")[0]
                mod = a.name if a.asname else a.name.split(".")[0]
                (internal if mod in modules else external).add(local)
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name == "*":
                    continue
                local = a.asname or a.name
                mod = node.module or ""
                is_internal = (node.level > 0 or mod in modules or f"{mod}.{a.name}" in modules)
                (internal if is_internal else external).add(local)
    return internal, external


# ---------------------------------------------------------------- repository

@dataclass
class RepoSymbols:
    """Definition sites and import bindings for every file of one repository."""
    sites: dict[str, list[DefSite]]                    # name -> sites, in file then line order
    modules: frozenset[str]
    internal_names: dict[str, set[str]]               # file -> names bound by repository imports
    external_names: dict[str, set[str]]               # file -> names bound only by external imports
    unparsable: list[str] = field(default_factory=list)

    @classmethod
    def from_files(cls, files: dict[str, str]) -> "RepoSymbols":
        modules = module_names(files)
        sites: dict[str, list[DefSite]] = {}
        internal_names: dict[str, set[str]] = {}
        external_names: dict[str, set[str]] = {}
        unparsable = []
        for path in sorted(files):
            try:
                tree = parse(files[path])
            except (SyntaxError, ValueError, RecursionError):
                unparsable.append(path)
                continue
            for s in file_definitions(path, tree):
                sites.setdefault(s.name, []).append(s)
            internal, external = import_bindings(tree, modules)
            internal_names[path] = internal
            external_names[path] = external - internal
        return cls(sites, modules, internal_names, external_names, unparsable)

    def lookup(self, name: str) -> list[DefSite]:
        return self.sites.get(name, [])


# ---------------------------------------------------------------- tasks

_IDENT = r"[^\W\d]\w*"
_TARGET = re.compile(_IDENT)
_RECEIVER = re.compile(rf"(?<![\w.])({_IDENT}(?:\.{_IDENT})*)\.$")


def task_target(groundtruth: str) -> str | None:
    """The identifier the ground truth starts with, or None."""
    m = _TARGET.match(groundtruth)
    return m.group(0) if m else None


def task_receiver(prompt: str) -> tuple[str | None, str]:
    """The dotted name before the prompt's final dot, and its kind.

    Kinds: "self" (self or self.x...), "name" (a plain name), "dotted"
    (a.b), "expression" (the dot follows a call, index or literal, as in
    `foo().`), "none" (the prompt does not end with a dot).
    """
    if not prompt.endswith("."):
        return None, "none"
    m = _RECEIVER.search(prompt)
    if m is None:
        return None, "expression"
    receiver = m.group(1)
    root = receiver.split(".")[0]
    if root == "self":
        return receiver, "self"
    return receiver, "dotted" if "." in receiver else "name"


@dataclass(frozen=True)
class Resolution:
    status: str
    target: str | None
    receiver: str | None
    receiver_kind: str
    sites: tuple[DefSite, ...]     # candidate sites outside the current file, in file then line order
    primary: DefSite | None        # set only when status is "unique"

    @property
    def kind(self) -> str | None:
        return self.primary.kind if self.primary else None

    def to_dict(self) -> dict:
        return {
            "status": self.status, "target": self.target, "receiver": self.receiver,
            "receiver_kind": self.receiver_kind, "kind": self.kind,
            "sites": [s.to_dict() for s in self.sites],
            "primary": self.primary.to_dict() if self.primary else None,
        }


def resolve(symbols: RepoSymbols, current_file: str, prompt: str, groundtruth: str) -> Resolution:
    """Find the definition of a task's target name (see module docstring for the statuses)."""
    target = task_target(groundtruth)
    receiver, receiver_kind = task_receiver(prompt)
    all_sites = symbols.lookup(target) if target else []
    others = tuple(s for s in all_sites if s.file != current_file)

    def result(status: str, primary: DefSite | None = None, sites=others) -> Resolution:
        return Resolution(status, target, receiver, receiver_kind, tuple(sites), primary)

    if target is None:
        return result("no_target")
    if current_file not in symbols.external_names:
        return result("current_file_unparsable")
    if receiver_kind in ("name", "dotted") and receiver.split(".")[0] in symbols.external_names[current_file]:
        return result("external_receiver")
    if any(s.file == current_file for s in all_sites):
        return result("in_current_file")
    if not others:
        return result("not_found")
    if len({s.file for s in others}) > 1:
        return result("ambiguous_files")
    if len({s.owner for s in others}) > 1:
        return result("ambiguous_owner")
    primary = min(others, key=lambda s: (s.line, KINDS.index(s.kind)))
    if primary.owner is None:
        imported = (receiver_kind in ("name", "dotted")
                    and receiver.split(".")[0] in symbols.internal_names[current_file])
        if not imported:
            return result("receiver_mismatch")
    return result("unique", primary)


# ---------------------------------------------------------------- uses

def oracle_snippet(site: DefSite, files: dict[str, str]) -> tuple[str, str]:
    """(path, text) of the definition unit handed to the model in the oracle condition.

    Members get their enclosing class headers first (decorators and the
    `class` line), so a one-line class attribute still shows which class it
    belongs to. Indentation is kept as in the file. The text is not cut to
    any budget here; the packer does that, from the end, so the header
    always survives.
    """
    lines = split_lines(files[site.file])
    parts = ["".join(lines[a:b]) for a, b in site.header]
    parts.append("".join(lines[site.start_line:site.end_line]))
    text = "".join(parts)
    return site.file, text if text.endswith("\n") else text + "\n"


def is_relevant(chunk: Chunk, sites) -> bool:
    """True if the chunk holds the defining line of any of the sites."""
    return any(chunk.file == s.file and chunk.contains_line(s.line) for s in sites)
