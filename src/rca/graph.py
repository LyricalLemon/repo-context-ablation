"""Symbol graph: from the names near the cursor to their definitions (H1).

AI-written (Claude Code, 22 Dec 2026), disclosed in the AI-use log.

RepoGraph holds the definitions, imports and class bases of every file except
the one being completed. expand() reads the current file up to the cursor, looks
at the names in its last lines (the same window BM25 takes its query from) and
returns the definitions they lead to, best first. It is never given the target
name or the rest of the line: its only inputs are the other files, the current
path and the text before the cursor.

What is followed
----------------
- an imported name to its definition, through re-exports (`from .core import
  Engine` in an __init__.py) and star imports;
- a module to its contents, when it is the receiver (`utils.`), and
  `utils.load` to that function;
- a variable, parameter or attribute to its class: `x = Foo()`, `x: Foo`,
  `self.x = Foo()`, `def f(x: Foo)`, `with Foo() as x`, a call to a function
  whose return annotation names a class, and a classmethod called on a class;
- a class to its base classes in other files. `self` counts as an instance of
  the class around the cursor.

Types come from names and annotations only. Nothing is executed, a variable
assigned twice takes its last resolvable type, and what cannot be resolved is
left out rather than matched by spelling.

Order
-----
The receiver (what the cursor follows: `utils`, `self.model`, or `make(x)`,
which stands for what make returns) comes first, then its class's bases, then the other names of the window by distance from the cursor.
Each definition appears once. A module is offered only for the receiver:
elsewhere, naming `utils` says nothing about which part of it matters.

Units
-----
A unit is a set of line ranges of one file. A definition over `outline_over`
tokens is reduced to an outline made of the file's own lines: the class header,
method signatures, class attributes and the first assignment of each
`self.x`; for a module, its functions, classes (outlined) and variables. A
long function keeps its first lines.
"""

import ast
import re
from dataclasses import dataclass, field, replace

from rca.chunking import Chunk, split_lines
from rca.packer import MIN_REMAINING, Packed, count_tokens, cut_snippet_end, pack
from rca.prompt import render_snippets
from rca.symbols import DefSite, _class_header, _unit_span, parse

MAX_HOPS = 24  # nested lookups before giving up: one name can take several, and import cycles must end
MAX_BASES = 6  # levels of base classes followed above a class

_CHAIN = re.compile(r"(?<![\w.])[^\W\d]\w*(?:\.[^\W\d]\w*)*")


# ---------------------------------------------------------------- one file

@dataclass
class ClassInfo:
    qualname: str
    node: ast.ClassDef
    members: dict[str, ast.stmt] = field(default_factory=dict)        # methods, nested classes, class attributes
    self_attrs: dict[str, list] = field(default_factory=dict)         # x -> [(statement, method node)]


@dataclass
class FileInfo:
    path: str
    tree: ast.Module
    top: dict[str, ast.stmt] = field(default_factory=dict)            # top-level name -> defining statement
    imports: dict[str, tuple[str, str | None, int]] = field(default_factory=dict)  # local -> (module, name, level)
    stars: list[tuple[str, int]] = field(default_factory=list)
    classes: dict[str, ClassInfo] = field(default_factory=dict)       # qualified name -> class


def _blocks(node: ast.stmt) -> list[list[ast.stmt]]:
    """Statement lists nested in a compound statement that opens no new scope."""
    out = [getattr(node, f, []) for f in ("body", "orelse", "finalbody")]
    out += [h.body for h in getattr(node, "handlers", [])]
    out += [c.body for c in getattr(node, "cases", [])]
    return out


def _flat(body: list[ast.stmt]):
    """Statements of a scope, including those inside if, try, for and with blocks."""
    for node in body:
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for block in _blocks(node):
                yield from _flat(block)


def _targets(node: ast.stmt) -> list[ast.expr]:
    if isinstance(node, ast.Assign):
        return node.targets
    return [node.target] if isinstance(node, ast.AnnAssign) else []


def _with_targets(node: ast.stmt) -> list[ast.expr]:
    if not isinstance(node, (ast.With, ast.AsyncWith)):
        return []
    return [i.optional_vars for i in node.items if i.optional_vars is not None]


def _with_value(node, name: str) -> ast.expr | None:
    """The expression bound to `name` by `with expr as name`."""
    return next((i.context_expr for i in node.items
                 if isinstance(i.optional_vars, ast.Name) and i.optional_vars.id == name), None)


def _is_self_attr(e: ast.expr) -> bool:
    return isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id == "self"


def _read_class(node: ast.ClassDef, qualname: str, info: FileInfo) -> None:
    c = ClassInfo(qualname, node)
    info.classes[qualname] = c
    for stmt in _flat(node.body):
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            c.members.setdefault(stmt.name, stmt)
            for sub in ast.walk(stmt):
                for t in _targets(sub):
                    for e in ast.walk(t):
                        if _is_self_attr(e) and isinstance(e.ctx, ast.Store):
                            c.self_attrs.setdefault(e.attr, []).append((sub, stmt))
        elif isinstance(stmt, ast.ClassDef):
            c.members.setdefault(stmt.name, stmt)
            _read_class(stmt, f"{qualname}.{stmt.name}", info)
        else:
            for t in _targets(stmt):
                if isinstance(t, ast.Name):
                    c.members.setdefault(t.id, stmt)


def _read_import(stmt: ast.stmt, imports: dict, stars: list) -> None:
    if isinstance(stmt, ast.Import):
        for a in stmt.names:
            if a.asname:
                imports[a.asname] = (a.name, None, 0)
            else:  # `import a.b` binds a; a.b is then reached as an attribute
                imports[a.name.split(".")[0]] = (a.name.split(".")[0], None, 0)
    elif isinstance(stmt, ast.ImportFrom):
        for a in stmt.names:
            if a.name == "*":
                stars.append((stmt.module or "", stmt.level))
            else:
                imports[a.asname or a.name] = (stmt.module or "", a.name, stmt.level)


def read_file(path: str, tree: ast.Module) -> FileInfo:
    info = FileInfo(path, tree)
    for stmt in _flat(tree.body):
        _read_import(stmt, info.imports, info.stars)
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            info.top.setdefault(stmt.name, stmt)
            if isinstance(stmt, ast.ClassDef) and stmt.name not in info.classes:
                _read_class(stmt, stmt.name, info)
        for t in _targets(stmt) + _with_targets(stmt):
            for e in ast.walk(t):
                if isinstance(e, ast.Name) and isinstance(e.ctx, ast.Store):
                    info.top.setdefault(e.id, stmt)
    return info


# ---------------------------------------------------------------- the text before the cursor

def _indent(line: str) -> str:
    return line[:len(line) - len(line.lstrip())]


def _close_open_tries(lines: list[str]) -> str:
    """`except` clauses for the try blocks still open at the end, innermost first."""
    out, limit = [], None
    for line in reversed(lines):
        if not line.strip():
            continue
        width = len(_indent(line))
        if limit is None or width < limit:
            if limit is not None and re.match(r"\s*try\s*:", line):
                out.append(f"{_indent(line)}except Exception:\n{_indent(line)}    pass\n")
            limit = width
    return "".join(out)


def parse_prefix(text: str, max_dropped: int = 60) -> tuple[ast.Module | None, int]:
    """Parse a file cut off at the cursor: (tree, trailing lines dropped).

    The last statement is usually unfinished. Lines are dropped from the end
    until the rest parses, trying each time to complete an open block with
    `pass` and open try statements with an except clause. (None, 0) if nothing
    parses within `max_dropped` lines.
    """
    lines = text.split("\n")
    for dropped in range(min(max_dropped, len(lines)) + 1):
        kept = lines[:len(lines) - dropped]
        body = "\n".join(kept) + "\n"
        last = next((x for x in reversed(kept) if x.strip()), "")
        ind = _indent(last)
        tries = _close_open_tries(kept)
        for filler in ("", f"{ind}    pass\n", f"{ind}\tpass\n"):
            # with a filler, the last line itself may be the `try:` left open
            closing = _close_open_tries(kept + [filler.rstrip("\n")]) if filler else tries
            try:
                return parse(body + filler + closing), dropped
            except (SyntaxError, ValueError, RecursionError):
                continue
    return None, 0


@dataclass(frozen=True)
class Window:
    receiver: str | None        # dotted name the cursor follows
    called: bool                # True for `foo(x)` + ".": the receiver is what foo returns
    others: tuple[str, ...]     # the other dotted names, nearest the cursor first


def _before_call(text: str) -> int | None:
    """Where the bracket closing at the end of `text` opens, or None."""
    depth = 0
    for i in range(len(text) - 1, -1, -1):
        if text[i] in ")]}":
            depth += 1
        elif text[i] in "([{":
            depth -= 1
            if depth == 0:
                return i if text[i] == "(" else None
    return None


def read_window(text: str) -> Window:
    """The names in the text before the cursor. Brackets inside strings are not
    treated specially, so a call holding an unbalanced one has no receiver."""
    found = [(m.group(0), m.end()) for m in _CHAIN.finditer(text)]
    end, called = len(text), False
    if text.endswith(")"):
        opens = _before_call(text)
        if opens is not None:
            end, called = opens, True
    receiver = next((name for name, e in found if e == end), None)
    others = dict.fromkeys(name for name, e in reversed(found) if not (e == end and name == receiver))
    return Window(receiver, called and receiver is not None, tuple(n for n in others if n != receiver))


# ---------------------------------------------------------------- entities and units

@dataclass(frozen=True)
class Entity:
    """Something a name can mean. `instance` marks an object of the class."""
    kind: str               # module, class, function, variable
    file: str
    name: str               # dotted qualified name in the file; "" for a module
    instance: bool = False


@dataclass(frozen=True)
class Unit:
    file: str
    name: str
    kind: str
    via: str                              # receiver, base or name: how it was reached
    ranges: tuple[tuple[int, int], ...]   # 0-based [start, end), in file order
    outline: bool

    def to_dict(self) -> dict:
        return {"file": self.file, "name": self.name, "kind": self.kind, "via": self.via,
                "ranges": [list(r) for r in self.ranges], "outline": self.outline}


def merge_ranges(ranges) -> tuple[tuple[int, int], ...]:
    out: list[list[int]] = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        elif b > a:
            out.append([a, b])
    return tuple((a, b) for a, b in out)


def range_text(lines: list[str], ranges) -> str:
    return "".join("".join(lines[a:b]) for a, b in ranges)


def cut_ranges(ranges, n_lines: int) -> tuple[tuple[int, int], ...]:
    """The first `n_lines` lines of the ranges."""
    out = []
    for a, b in ranges:
        if n_lines <= 0:
            break
        out.append((a, min(b, a + n_lines)))
        n_lines -= b - a
    return tuple(out)


def _signature(node) -> tuple[int, int]:
    """Decorators and the `def ...:` line(s), without the body."""
    start, _ = _unit_span(node)
    return start, max(_unit_span(node.body[0])[0], node.lineno)


def _short(node: ast.stmt) -> tuple[int, int]:
    """An assignment, cut to its first three lines (long tables say little)."""
    return node.lineno - 1, min(node.end_lineno, node.lineno + 2)


def class_outline(c: ClassInfo, info: FileInfo) -> list[tuple[int, int]]:
    out = [_class_header(c.node)]
    for name, stmt in c.members.items():
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(_signature(stmt))
        elif isinstance(stmt, ast.ClassDef):
            out.append(_class_header(stmt))
        else:
            out.append(_short(stmt))
    for sites in c.self_attrs.values():
        out.append(_short(sites[0][0]))
    return out


def module_outline(info: FileInfo) -> list[tuple[int, int]]:
    out = []
    for name, stmt in info.top.items():
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(_signature(stmt))
        elif isinstance(stmt, ast.ClassDef):
            out += class_outline(info.classes[name], info)
        elif not isinstance(stmt, (ast.With, ast.AsyncWith)):
            out.append(_short(stmt))
    return out


# ---------------------------------------------------------------- the graph

class RepoGraph:
    def __init__(self, files: dict[str, str]):
        self.lines = {p: split_lines(t) for p, t in files.items()}
        self.info: dict[str, FileInfo] = {}
        for path in sorted(files):
            try:
                self.info[path] = read_file(path, parse(files[path]))
            except (SyntaxError, ValueError, RecursionError):
                continue
        self._by_module: dict[str, list[str]] = {}  # every dotted suffix of a file's module path -> files
        for path in sorted(files):
            parts = _module_parts(path)
            for i in range(len(parts)):
                self._by_module.setdefault(".".join(parts[i:]), []).append(path)
        self._packages = {tuple(p.split("/")[:i]) for p in files for i in range(1, p.count("/") + 1)}

    # --- modules

    def find_module(self, module: str, level: int, from_path: str) -> str | None:
        """The file a module name refers to when imported from `from_path`.

        A package without an __init__.py has no file, so None. An absolute name
        may match several files by suffix (src/ layouts, scripts beside their
        modules): a match at the repository root wins, then the file sharing the
        longest folder path with the importer, then the first by path.
        """
        if level:
            base = from_path.split("/")[:-1]
            if level - 1 > len(base):
                return None
            base = base[:len(base) - (level - 1)]
            stem = "/".join(base + (module.split(".") if module else []))
            for path in (f"{stem}.py", f"{stem}/__init__.py" if stem else "__init__.py"):
                if path in self.lines:
                    return path
            return None
        found = self._by_module.get(module, [])
        if not found:
            return None
        here = from_path.split("/")[:-1]

        def shared(path: str) -> int:
            n = 0
            for a, b in zip(here, path.split("/")[:-1]):
                if a != b:
                    break
                n += 1
            return n

        return min(found, key=lambda p: (".".join(_module_parts(p)) != module, -shared(p), p))

    def _submodule(self, module: str, name: str, level: int, from_path: str) -> str | None:
        return self.find_module(f"{module}.{name}" if module else name, level, from_path)

    # --- names to entities

    def in_file(self, info: FileInfo, name: str, hops: int = 0) -> Entity | None:
        """What `name` means at the top level of a file."""
        if hops > MAX_HOPS:
            return None
        stmt = info.top.get(name)
        if isinstance(stmt, ast.ClassDef):
            return Entity("class", info.path, name)
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return Entity("function", info.path, name)
        if stmt is not None:
            return Entity("variable", info.path, name)
        if name in info.imports:
            return self.imported(info, info.imports[name], hops + 1)
        for module, level in info.stars:
            path = self.find_module(module, level, info.path)
            if path in self.info and path != info.path:
                e = self.in_file(self.info[path], name, hops + 1)
                if e:
                    return e
        return None

    def imported(self, info: FileInfo, binding: tuple[str, str | None, int], hops: int) -> Entity | None:
        module, name, level = binding
        if name is None:
            path = self.find_module(module, level, info.path)
            if path:
                return Entity("module", path, "")
            # a package folder without __init__.py: keep the dotted name, so `a.b` can still resolve
            known = any(p[-1] == module for p in self._packages)
            return Entity("module", f"?{module}", "") if known else None
        path = self.find_module(module, level, info.path)
        if path in self.info and path != info.path:
            e = self.in_file(self.info[path], name, hops)
            if e:
                return e
        sub = self._submodule(module, name, level, info.path)
        return Entity("module", sub, "") if sub else None

    def attribute(self, e: Entity, name: str, scope: "Scope", hops: int = 0) -> Entity | None:
        """What `e.name` means."""
        if hops > MAX_HOPS:
            return None
        if e.kind == "module":
            if e.file.startswith("?"):
                dotted = f"{e.file[1:]}.{name}"
                path = self.find_module(dotted, 0, scope.info.path)
                return Entity("module", path or f"?{dotted}", "") if path or dotted.split(".")[-1] in {
                    p[-1] for p in self._packages} else None
            info = self.info.get(e.file)
            found = self.in_file(info, name, hops + 1) if info else None
            if found:
                return found
            if e.file.endswith("__init__.py"):
                folder = e.file[:-len("__init__.py")]
                for path in (f"{folder}{name}.py", f"{folder}{name}/__init__.py"):
                    if path in self.lines:
                        return Entity("module", path, "")
            return None
        info = scope.info if e.file == scope.info.path else self.info.get(e.file)
        if info is None:
            return None
        if e.kind == "variable":
            typed = self.value_type(e, scope, hops + 1)
            return self.attribute(typed, name, scope, hops + 1) if typed else None
        if e.kind != "class":
            return None
        c = info.classes.get(e.name)
        if c is None:
            return None
        inner = Scope(self, info) if info is not scope.info else scope
        member = c.members.get(name)
        if isinstance(member, ast.ClassDef):
            return Entity("class", e.file, f"{e.name}.{name}")
        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(isinstance(d, ast.Name) and d.id in ("property", "cached_property") for d in member.decorator_list):
                return inner.annotation(member.returns, hops + 1)
            return Entity("function", e.file, f"{e.name}.{name}")
        for stmt, method in reversed(c.self_attrs.get(name, [])):
            t = inner.statement_type(stmt, method, hops + 1)
            if t:
                return t
        if member is not None:
            t = inner.statement_type(member, None, hops + 1)
            if t:
                return t
        for base in self.bases(e, scope, hops + 1):
            t = self.attribute(base, name, scope, hops + 1)
            if t:
                return t
        return None

    def bases(self, e: Entity, scope: "Scope", hops: int = 0) -> list[Entity]:
        """The base classes of a class entity that resolve to repository classes."""
        info = scope.info if e.file == scope.info.path else self.info.get(e.file)
        c = info.classes.get(e.name) if info else None
        if c is None or hops > MAX_HOPS:
            return []
        inner = Scope(self, info) if info is not scope.info else scope
        out = []
        for b in c.node.bases:
            t = inner.expression(b.value if isinstance(b, ast.Subscript) else b, hops + 1)
            if t and t.kind == "class" and (t.file, t.name) != (e.file, e.name):
                out.append(Entity("class", t.file, t.name))
        return out

    def value_type(self, e: Entity, scope: "Scope", hops: int) -> Entity | None:
        """The class of a module-level variable (`logger = Logger()`)."""
        info = scope.info if e.file == scope.info.path else self.info.get(e.file)
        stmt = info.top.get(e.name) if info else None
        if stmt is None or hops > MAX_HOPS:
            return None
        inner = Scope(self, info)
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            return inner.expression(_with_value(stmt, e.name), hops + 1)
        return inner.statement_type(stmt, None, hops + 1)

    # --- units

    def unit(self, e: Entity, via: str, tokenizer, outline_over: int) -> Unit | None:
        """The text for an entity, as line ranges, outlined if it is long."""
        info = self.info.get(e.file)
        if info is None:
            return None
        lines = self.lines[e.file]
        if e.kind == "module":
            whole, outline = [(0, len(lines))], module_outline(info)
            name = e.file
        elif e.kind == "class":
            c = info.classes[e.name]
            whole, outline, name = [_unit_span(c.node)], class_outline(c, info), e.name
        elif e.kind == "function":
            owner, _, short = e.name.rpartition(".")
            node = info.classes[owner].members[short] if owner else info.top[short]
            header = [_class_header(info.classes[owner].node)] if owner else []
            whole, outline, name = header + [_unit_span(node)], None, e.name
        else:
            stmt = info.top[e.name]
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                return None  # the whole block is not a definition
            whole, outline, name = [(stmt.lineno - 1, stmt.end_lineno)], None, e.name

        def tokens(ranges) -> int:
            return count_tokens(tokenizer, render_snippets([(e.file, range_text(lines, ranges))]))

        ranges, outlined = merge_ranges(whole), False
        if tokens(ranges) > outline_over:
            outlined = True
            if outline:
                ranges = merge_ranges(outline)
            else:  # a long function or table keeps its first lines
                _, dropped = cut_snippet_end(tokenizer, e.file, range_text(lines, ranges), outline_over)
                ranges = cut_ranges(ranges, sum(b - a for a, b in ranges) - dropped)
        if not range_text(lines, ranges).strip():
            return None
        return Unit(e.file, name, e.kind, via, ranges, outlined)


def _module_parts(path: str) -> list[str]:
    parts = path[:-3].split("/")
    return parts[:-1] if parts[-1] == "__init__" else parts


# ---------------------------------------------------------------- scopes

class Scope:
    """Name lookup inside one file: optionally inside a class and functions."""

    def __init__(self, graph: RepoGraph, info: FileInfo, cls: str | None = None, functions=()):
        self.graph, self.info, self.cls = graph, info, cls
        self.functions = tuple(functions)  # outermost first

    def local(self, name: str, hops: int) -> tuple[bool, Entity | None]:
        """(is it a local of an enclosing function, what it is)."""
        for fn in reversed(self.functions):
            bound, result = False, None
            for stmt in _flat(fn.body):
                imports: dict = {}
                _read_import(stmt, imports, [])
                if name in imports:
                    bound, result = True, self.graph.imported(self.info, imports[name], hops + 1) or result
                for t in _targets(stmt):
                    if isinstance(t, ast.Name) and t.id == name:
                        bound = True
                        result = self.statement_type(stmt, None, hops + 1) or result
                if isinstance(stmt, (ast.With, ast.AsyncWith)):
                    value = _with_value(stmt, name)
                    if value is not None:
                        bound, result = True, self.expression(value, hops + 1) or result
            a = fn.args
            for arg in a.posonlyargs + a.args + a.kwonlyargs:
                if arg.arg == name:
                    bound, result = True, result or self.annotation(arg.annotation, hops + 1)
            if bound:
                return True, result
        return False, None

    def name(self, name: str, hops: int = 0) -> Entity | None:
        if hops > MAX_HOPS:
            return None
        if name in ("self", "cls") and self.cls:
            return Entity("class", self.info.path, self.cls, instance=name == "self")
        bound, e = self.local(name, hops)
        return e if bound else self.graph.in_file(self.info, name, hops)

    def expression(self, e: ast.expr | None, hops: int = 0) -> Entity | None:
        """What an expression evaluates to, where names and annotations tell."""
        if e is None or hops > MAX_HOPS:
            return None
        if isinstance(e, ast.Name):
            return self.name(e.id, hops + 1)
        if isinstance(e, ast.Attribute):
            owner = self.expression(e.value, hops + 1)
            return self.graph.attribute(owner, e.attr, self, hops + 1) if owner else None
        if isinstance(e, ast.Await):
            return self.expression(e.value, hops + 1)
        if isinstance(e, ast.Call):
            return self.called(self.expression(e.func, hops + 1), hops + 1)
        return None

    def called(self, f: Entity | None, hops: int = 0) -> Entity | None:
        """What calling `f` gives: an instance of a class, or what a function is annotated to return."""
        if f is None or hops > MAX_HOPS:
            return None
        if f.kind == "class" and not f.instance:
            return Entity("class", f.file, f.name, instance=True)
        return self._returned(f, hops + 1) if f.kind == "function" else None

    def _returned(self, f: Entity, hops: int) -> Entity | None:
        info = self.info if f.file == self.info.path else self.graph.info.get(f.file)
        owner, _, short = f.name.rpartition(".")
        node = info.classes[owner].members[short] if owner else info.top[short]
        t = Scope(self.graph, info, cls=owner or None).annotation(node.returns, hops + 1)
        if t is None and owner and any(isinstance(d, ast.Name) and d.id == "classmethod"
                                       for d in node.decorator_list):
            return Entity("class", f.file, owner, instance=True)
        return t

    def annotation(self, a: ast.expr | None, hops: int = 0) -> Entity | None:
        """An instance of the first repository class named in an annotation
        (Foo, "Foo", Optional[Foo], Foo | None, m.Foo)."""
        if a is None or hops > MAX_HOPS:
            return None
        if isinstance(a, ast.Constant):
            if not isinstance(a.value, str):
                return None
            try:
                a = ast.parse(a.value, mode="eval").body
            except (SyntaxError, ValueError):
                return None
        if isinstance(a, (ast.Name, ast.Attribute)):
            e = self.expression(a, hops + 1)
            return Entity("class", e.file, e.name, instance=True) if e and e.kind == "class" else None
        for child in ast.iter_child_nodes(a):
            if isinstance(child, ast.expr):
                e = self.annotation(child, hops + 1)
                if e:
                    return e
        return None

    def statement_type(self, stmt: ast.stmt, method, hops: int) -> Entity | None:
        """The type an assignment gives its target. `method` is the function it sits in, if any."""
        scope = self
        if method is not None:
            owner = next((q for q, c in self.info.classes.items() if method in c.members.values()), None)
            scope = Scope(self.graph, self.info, owner, (method,))
        if isinstance(stmt, ast.AnnAssign):
            return scope.annotation(stmt.annotation, hops + 1) or scope.expression(stmt.value, hops + 1)
        if isinstance(stmt, ast.Assign) and not any(isinstance(t, (ast.Tuple, ast.List)) for t in stmt.targets):
            return scope.expression(stmt.value, hops + 1)
        return None


def cursor_scope(graph: RepoGraph, info: FileInfo, cursor_indent: int) -> Scope:
    """The class and functions around the end of the text, by position and the
    cursor line's indentation (a finished function above an unindented cursor
    is not around it)."""
    cls, functions, body = None, [], info.tree.body
    while body:
        node = body[-1]
        if node.col_offset >= cursor_indent and not isinstance(node, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
            break
        if isinstance(node, ast.ClassDef):
            cls = f"{cls}.{node.name}" if cls and not functions else node.name
            body = node.body
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node)
            body = node.body
        else:
            blocks = [b for b in _blocks(node) if b]
            body = max(blocks, key=lambda b: b[-1].end_lineno) if blocks else []
    return Scope(graph, info, cls if cls in info.classes else None, functions)


# ---------------------------------------------------------------- expansion

@dataclass(frozen=True)
class Expansion:
    units: list[Unit]           # best first
    receiver: str | None
    parsed: bool
    lines_dropped: int


def expand(graph: RepoGraph, current_path: str, prefix: str, window: str, tokenizer,
           outline_over: int) -> Expansion:
    """Definitions reached from the names in `window`, best first.

    `prefix` is the current file up to the cursor, and `window` its last lines.
    The whole prefix is read for imports and types; only names in the window
    start a walk.
    """
    if not prefix.endswith(window):
        raise ValueError("the window must be the end of the prefix")
    if current_path in graph.lines:
        raise ValueError("the graph holds the current file, whose text after the cursor contains the answer")
    tree, dropped = parse_prefix(prefix)
    if tree is None:
        return Expansion([], None, False, 0)
    info = read_file(current_path, tree)
    lines = split_lines(prefix)
    scope = cursor_scope(graph, info, len(_indent(lines[-1])) if lines else 0)
    names = read_window(window)

    found: list[tuple[Entity, str]] = []

    def follow(chain: str, via: str, called: bool = False) -> None:
        first, *rest = chain.split(".")
        path = [scope.name(first)]
        for part in rest:
            if path[-1] is None:
                break
            path.append(graph.attribute(path[-1], part, scope))
        if called:
            path.append(scope.called(path[-1]))
        reached = [e for e in path if e is not None]
        for e in reversed(reached):  # the most specific first
            if e.kind == "module" and not (via == "receiver" and e is path[-1]):
                continue
            typed = graph.value_type(e, scope, 0) if e.kind == "variable" else None
            if typed and typed.kind == "class":  # the class before the line that creates the object
                found.extend([(typed, via), (e, via)])
                e = typed
            else:
                found.append((e, via))
            if e.kind == "class":
                level, seen = [e], {(e.file, e.name)}
                for _ in range(MAX_BASES):
                    level = [b for x in level for b in graph.bases(x, scope) if (b.file, b.name) not in seen]
                    seen |= {(b.file, b.name) for b in level}
                    found.extend((b, "base") for b in level)

    if names.receiver:
        follow(names.receiver, "receiver", names.called)
    for chain in names.others:
        follow(chain, "name")

    units, seen = [], set()
    for e, via in found:
        key = (e.kind, e.file, e.name)
        if key in seen or e.file == current_path:
            continue
        seen.add(key)
        u = graph.unit(e, via, tokenizer, outline_over)
        if u:
            units.append(u)
    return Expansion(units, names.receiver, True, dropped)


def holds_definition(unit: Unit, sites: list[DefSite]) -> bool:
    """True if the unit shows the defining line of any of the sites (cf. rca.symbols.is_relevant)."""
    return any(unit.file == s.file and any(a <= s.line < b for a, b in unit.ranges) for s in sites)


# ---------------------------------------------------------------- packing

MIN_CUT = 64    # a unit is cut to the room left only if at least this many tokens remain
MIN_LINES = 3   # a retrieved chunk's remainder beside the graph lines must have this many lines of code


@dataclass(frozen=True)
class PackedGraph:
    snippets: list[tuple[str, str]]                  # prompt order: best last, nearest the cursor
    units: list[Unit]                                # as shown (cut units have fewer lines), best first
    shown: dict[str, tuple[tuple[int, int], ...]]    # file -> lines shown
    tokens: int


def pack_graph(tokenizer, units: list[Unit], graph: RepoGraph, budget: int,
               min_remaining: int = MIN_REMAINING) -> PackedGraph:
    """Pack units best first into `budget` tokens. Units of one file share one
    snippet, in file order, so no line is shown twice."""

    def render(chosen: list[Unit]):
        shown, order = {}, {}
        for rank, u in enumerate(chosen):
            shown[u.file] = merge_ranges(shown.get(u.file, ()) + u.ranges)
            order.setdefault(u.file, rank)
        snippets = [(f, range_text(graph.lines[f], shown[f])) for f in sorted(shown, key=lambda f: -order[f])]
        return shown, snippets, count_tokens(tokenizer, render_snippets(snippets)) if snippets else 0

    chosen: list[Unit] = []
    shown, snippets, used = {}, [], 0
    for u in units:
        if budget - used < min_remaining:
            break
        trial = render(chosen + [u])
        if trial[2] > budget:
            if budget - used < MIN_CUT:
                continue
            lo, hi = 0, sum(b - a for a, b in u.ranges)  # longest head that fits
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if render(chosen + [replace(u, ranges=cut_ranges(u.ranges, mid))])[2] <= budget:
                    lo = mid
                else:
                    hi = mid - 1
            u = replace(u, ranges=cut_ranges(u.ranges, lo))
            if lo == 0 or not range_text(graph.lines[u.file], u.ranges).strip():
                continue
            trial = render(chosen + [u])
            if trial[2] > budget:  # token counts are not quite monotonic in lines
                continue
        chosen.append(u)
        shown, snippets, used = trial
    return PackedGraph(snippets, chosen, shown, used)


def chunks_beside(ranked: list[Chunk], packed: PackedGraph, files: dict[str, str]) -> list[Chunk]:
    """`ranked` without the lines the graph already shows, in the same order. A
    chunk that overlaps them is replaced by its remaining pieces."""
    out = []
    for c in ranked:
        shown = packed.shown.get(c.file, ())
        if not any(a < c.end_line and b > c.start_line for a, b in shown):
            out.append(c)
            continue
        lines, start = split_lines(files[c.file]), c.start_line
        for a, b in [*shown, (c.end_line, c.end_line)]:
            if min(a, c.end_line) > start:
                piece = lines[start:min(a, c.end_line)]
                if sum(bool(x.strip()) for x in piece) >= MIN_LINES:
                    out.append(Chunk(c.file, start, start + len(piece), "".join(piece)))
            start = max(start, b)
    return out


def pack_beside(tokenizer, ranked: list[Chunk], files: dict[str, str], packed: PackedGraph, budget: int) -> Packed:
    """Fill the budget left by the graph with `ranked` chunks, which go first in
    the block: the whole block fits `budget`."""
    rest = chunks_beside(ranked, packed, files)
    room = budget - (packed.tokens + 1 if packed.snippets else 0)  # 1 for the join
    while True:
        p = pack(tokenizer, rest, files, room)
        n = count_tokens(tokenizer, render_snippets(p.snippets + packed.snippets))
        if n <= budget:
            return p
        room -= n - budget  # tokenisation across the join added tokens; shrink and repack
