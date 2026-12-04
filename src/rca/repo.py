"""Reading a repository's Python files into memory.

AI-written (Claude Code, 26 Nov 2026), disclosed in the AI-use log.

Every pipeline component that looks at a repository (chunking, BM25, the
symbol index) takes the same input: a dict from path (relative to the
repository root, with "/" separators) to file text. This module builds it.

Files are read as UTF-8 with universal newlines, the same way
rca.data.cceval.verify_task reads them, so CRLF files become LF and line
numbers agree with the benchmark's. Only regular files are read: one
CrossCodeEval repository has a directory named "test_engine.py".
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RepoFiles:
    files: dict[str, str]                                    # path -> text
    undecodable: list[str] = field(default_factory=list)    # not valid UTF-8, left out
    not_regular: list[str] = field(default_factory=list)    # *.py paths that are directories or links


def read_py_files(repo_dir: str | Path) -> RepoFiles:
    """Read every regular .py file under repo_dir, in sorted path order."""
    root = Path(repo_dir)
    out = RepoFiles(files={})
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink() or not p.is_file():
            out.not_regular.append(rel)
            continue
        try:
            out.files[rel] = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            out.undecodable.append(rel)
    return out
