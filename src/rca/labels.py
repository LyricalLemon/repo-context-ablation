"""Syntax classes for the tokens of the true line (H2).

AI-written (Claude Code, 22 Dec 2026), disclosed in the AI-use log.

Labels are made on characters first, from the real, complete source file, and
are then carried over to each tokeniser's tokens. The character labels do not
depend on a tokeniser, so one rule serves every model.

Classes
-------
    keyword      def, return, in, not ... (True, False and None are literals)
    punctuation  operators, brackets, commas, dots
    local        a name defined in the current file: variables, parameters,
                 functions, classes, attributes of its own classes
    cross_file   a name defined in another file of the repository: the task's
                 target (found by rca.symbols), or a name that rca.graph
                 resolves there through imports and types
    external     a name from a library or a builtin
    unresolved   a name whose definition static analysis cannot place, such as
                 an attribute of an object of unknown type
    literal      numbers, strings (quotes included), True, False, None
    comment      comments
    layout       whitespace and newlines; not a class of interest

The synopsis lists six classes. external and unresolved are added so that
library names and guesses are not counted as local or cross-file. A name is
never called cross_file because it is spelled like something in the repository.

Tokens
------
Whitespace is ignored unless a token holds nothing else (layout). A token that
covers one class gets it. A token that covers several ("mixed", such as Qwen's
".name" or "(cur") gets the class of its word part, that is, whichever class
other than punctuation has most characters in it, the first on a tie. `mixed`
records it, so results can be given without those tokens too.
"""

import ast
import builtins
import io
import keyword
import tokenize
from dataclasses import dataclass

from rca.graph import Entity, FileInfo, RepoGraph, Scope, read_file
from rca.symbols import parse

CLASSES = ("keyword", "punctuation", "local", "cross_file", "external", "unresolved", "literal", "comment", "layout")
SYNTAX = ("keyword", "punctuation")
CONSTANTS = ("True", "False", "None")
BUILTINS = frozenset(dir(builtins))


@dataclass(frozen=True)
class Piece:
    """A labelled piece of the completion. Offsets are characters from its start."""
    start: int
    end: int
    text: str
    label: str
    why: str     # how a name was placed, for the check by hand

    def to_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "text": self.text, "label": self.label, "why": self.why}


# ---------------------------------------------------------------- names

def _bound(node) -> tuple[set[str], set[str]]:
    """(names bound in a function, module or class body, those bound by imports),
    without looking into nested functions and classes."""
    names, imported, skip = set(), set(), set()
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        a = node.args
        names |= {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs + [y for y in (a.vararg, a.kwarg) if y]}
    body = node.body if isinstance(node.body, list) else [node.body]
    stack = list(body)
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
            stack.extend(n.decorator_list)
            continue
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            names.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            local = {a.asname or a.name.split(".")[0] for a in n.names}
            names |= local
            imported |= local
        elif isinstance(n, ast.ExceptHandler) and n.name:
            names.add(n.name)
        elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
            names.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            skip |= set(n.names)
        elif isinstance(n, ast.Lambda):
            names |= _bound(n)[0]
        stack.extend(ast.iter_child_nodes(n))
    return names - skip, imported - skip


class NameClassifier:
    """Places the names of one file: local, cross_file, external or unresolved."""

    def __init__(self, graph: RepoGraph, path: str, source: str):
        self.graph = graph
        self.info: FileInfo = read_file(path, parse(source))
        self.lines = source.split("\n")
        self.nodes: dict[tuple[int, int], tuple[ast.AST, str, tuple]] = {}
        self._walk(self.info.tree, ())

    def _col(self, line: int, byte_col: int) -> int:
        """ast counts UTF-8 bytes; tokenize counts characters."""
        text = self.lines[line - 1]
        return byte_col if text.isascii() else len(text.encode("utf-8")[:byte_col].decode("utf-8"))

    def _walk(self, node: ast.AST, scopes: tuple) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Name):
                self.nodes[child.lineno, self._col(child.lineno, child.col_offset)] = (child, "name", scopes)
            elif isinstance(child, ast.Attribute):
                end = self._col(child.end_lineno, child.end_col_offset)
                self.nodes[child.end_lineno, end - len(child.attr)] = (child, "attribute", scopes)
            elif isinstance(child, ast.Call):
                for k in child.keywords:
                    if k.arg:
                        self.nodes[k.lineno, self._col(k.lineno, k.col_offset)] = (child, "argument", scopes)
            inner = scopes
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                inner = scopes + (child,)
            self._walk(child, inner)

    def _scope(self, scopes: tuple) -> Scope:
        cls, functions = None, []
        for s in scopes:
            if isinstance(s, ast.ClassDef):
                cls = f"{cls}.{s.name}" if cls and not functions else s.name
            elif not isinstance(s, ast.Lambda):
                functions.append(s)
        return Scope(self.graph, self.info, cls if cls in self.info.classes else None, functions)

    def _where(self, e: Entity) -> str:
        return "local" if e.file == self.info.path else "cross_file"

    def _imported(self, e: Entity | None, name: str) -> tuple[str, str]:
        return (self._where(e), f"import -> {e.file}") if e else ("external", "import from outside the repository")

    def name(self, name: str, scopes: tuple) -> tuple[str, str]:
        scope = self._scope(scopes)
        inside_function = False
        for s in reversed(scopes):
            if isinstance(s, ast.ClassDef) and inside_function:
                continue  # a class body's names are not visible in its methods
            inside_function |= not isinstance(s, ast.ClassDef)
            names, imported = _bound(s)
            if name in imported:
                return self._imported(scope.name(name), name)
            if name in names:
                return "local", "bound in an enclosing scope"
        if name in self.info.top or name in _bound(self.info.tree)[0] - _bound(self.info.tree)[1]:
            return "local", "bound at the top level"
        if name in self.info.imports:
            return self._imported(self.graph.in_file(self.info, name), name)
        e = self.graph.in_file(self.info, name)  # star imports
        if e:
            return self._where(e), f"star import -> {e.file}"
        if name in BUILTINS:
            return "external", "builtin"
        return "unresolved", "no binding found"

    def definer(self, owner: Entity, attr: str, scope: Scope, depth: int = 0) -> str | None:
        """The file that defines `attr` of an entity, or None."""
        if depth > 8:
            return None
        if owner.kind == "variable":
            typed = self.graph.value_type(owner, scope, 0)
            return self.definer(typed, attr, scope, depth + 1) if typed else None
        if owner.kind == "module":
            e = self.graph.attribute(owner, attr, scope)
            info = self.graph.info.get(owner.file)
            if info and attr in info.top:
                return owner.file
            return e.file if e and not e.file.startswith("?") else None
        if owner.kind != "class":
            return None
        info = self.info if owner.file == self.info.path else self.graph.info.get(owner.file)
        c = info.classes.get(owner.name) if info else None
        if c is None:
            return None
        if attr in c.members or attr in c.self_attrs:
            return owner.file
        for base in self.graph.bases(owner, scope):
            found = self.definer(base, attr, scope, depth + 1)
            if found:
                return found
        return None

    def _root_is_external(self, e: ast.expr, scopes: tuple) -> bool:
        """The expression starts at a library or builtin name: `np.linalg.norm`, `os.path.join(x)`."""
        while isinstance(e, (ast.Attribute, ast.Call, ast.Subscript)):
            e = e.func if isinstance(e, ast.Call) else e.value
        if isinstance(e, (ast.Constant, ast.JoinedStr, ast.List, ast.Dict, ast.Set, ast.Tuple)):
            return True  # a method of a builtin type
        return isinstance(e, ast.Name) and self.name(e.id, scopes)[0] == "external"

    def classify(self, line: int, col: int, text: str) -> tuple[str, str]:
        """(class, reason) of the identifier `text` at a 1-based line and 0-based column."""
        if (line, col) not in self.nodes:
            return "local", "part of a definition or import statement"
        node, role, scopes = self.nodes[line, col]
        if role == "name":
            return self.name(text, scopes)
        scope = self._scope(scopes)
        if role == "argument":  # a keyword argument is named by the function called
            f = scope.expression(node.func)
            if f is not None and f.kind in ("class", "function"):
                return self._where(f), f"argument of {f.name} in {f.file}"
            if self._root_is_external(node.func, scopes):
                return "external", "argument of a library call"
            return "unresolved", "argument of an unknown function"
        owner = scope.expression(node.value)
        if owner is not None:
            path = self.definer(owner, text, scope)
            if path:
                return ("local" if path == self.info.path else "cross_file"), f"attribute defined in {path}"
            return "unresolved", f"not found on {owner.name or owner.file}"
        if self._root_is_external(node.value, scopes):
            return "external", "attribute of a library object"
        return "unresolved", "attribute of an object of unknown type"


# ---------------------------------------------------------------- the line

def label_completion(classifier: NameClassifier, source: str, start: int, completion: str, target: str) -> list[Piece]:
    """Label the completion, which sits at character `start` of `source`, as "."
    + rest of the line + newline. `target` is the name after the dot, whose
    definition in another file is already established."""
    body = completion[:-1] if completion.endswith("\n") else completion
    if source[start:start + len(body)] != body:
        raise ValueError("the completion is not at this place in the source")
    if not body.startswith("." + target):
        raise ValueError(f"the completion does not start with .{target}")
    end = start + len(body)
    offsets = [0]
    for line in source.split("\n"):
        offsets.append(offsets[-1] + len(line) + 1)
    pieces = []
    for t in tokenize.generate_tokens(io.StringIO(source).readline):
        a, b = offsets[t.start[0] - 1] + t.start[1], offsets[t.end[0] - 1] + t.end[1]
        if a >= end:
            break
        if b <= start or a == b or not source[a:b].strip():
            continue
        why = ""
        if t.type == tokenize.NAME:
            if a == start + 1:
                label, why = "cross_file", "the task's target"
            elif t.string in CONSTANTS:
                label = "literal"
            elif keyword.iskeyword(t.string):
                label = "keyword"
            else:
                label, why = classifier.classify(*t.start, t.string)
        elif t.type == tokenize.OP:
            label = "punctuation"
        elif t.type == tokenize.COMMENT:
            label = "comment"
        elif t.type in (tokenize.NUMBER, tokenize.STRING, tokenize.FSTRING_START, tokenize.FSTRING_MIDDLE,
                        tokenize.FSTRING_END):
            label = "literal"
        else:
            continue
        a, b = max(a, start), min(b, end)
        pieces.append(Piece(a - start, b - start, source[a:b], label, why))
    # What lies between pieces must be layout, or a backslash that joins lines, or the
    # doubled braces of an f-string, which tokenize reports as one character.
    covered = [False] * len(body)
    for p in pieces:
        covered[p.start:p.end] = [True] * (p.end - p.start)
    for i, c in enumerate(body):
        if not covered[i] and not c.isspace():
            pieces.append(Piece(i, i + 1, c, "literal" if c in "{}" else "punctuation", "not a token of its own"))
    return sorted(pieces, key=lambda p: p.start)


def label_token(pieces: list[Piece], start: int, end: int) -> tuple[str, bool]:
    """(class, mixed) of the token covering completion characters [start, end)."""
    share: dict[str, int] = {}
    for p in pieces:
        n = min(end, p.end) - max(start, p.start)
        if n > 0:
            share[p.label] = share.get(p.label, 0) + n
    if not share:
        return "layout", False
    words = {k: v for k, v in share.items() if k != "punctuation"}
    label = max(words, key=words.get) if words else "punctuation"  # max keeps the first on a tie
    return label, len(share) > 1
