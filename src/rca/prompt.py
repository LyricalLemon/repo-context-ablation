"""Prompt formats: plain (shared by both models) and Qwen's native format.

AI-written (Claude Code, 20 Nov 2026), disclosed in the AI-use log.

Plain: each file is introduced by a "# file: <path>" comment line. Retrieved
files come first, then the current file up to the cursor. Qwen's native
<|repo_name|> / <|file_sep|> format (below) is a pilot comparison only.

render_snippets (added 4 Dec 2026, also AI-written) is the retrieved block
alone, so the packer counts exactly what the prompt holds.

backed_up_cursor (added 26 Nov 2026, also AI-written) holds the measured-line
rule decided on 22 Nov: the cursor is backed up by one character, so the
measured line is "." + ground truth + newline.

native_prompt and render_snippets_native (added 18 Dec 2026, also AI-written)
are Qwen2.5-Coder's repository format, for pilot gate 3. Source: the
Qwen2.5-Coder technical report (Hui et al., 2024, arXiv 2409.12186v3),
section 3.2.2, Figure 4 "Repo-Level FIM format", read from the PDF on
18 Dec 2026:

    <|repo_name|>{repo_name}
    <|file_sep|>{file_path1}
    {file_content1}
    <|file_sep|>{file_path2}
    {file_content2}
    <|file_sep|>{file_path3}
    <|fim_prefix|>{code_pre}<|fim_suffix|>{code_suf}<|fim_middle|>{code_fim}<|endoftext|>

Used left to right, without FIM: the current file's content follows its
<|file_sep|> path line directly, up to the cursor. Each marker opens a line
and each file's content ends with a newline, so there is no blank line
between files (plain_prompt has one). The report does not say what form
repo_name takes; the pilot uses "owner/name" (Noah Dias's decision, 18 Dec).
"""

NATIVE_REPO = "<|repo_name|>"
NATIVE_FILE = "<|file_sep|>"


def render_snippets(snippets: list[tuple[str, str]]) -> str:
    """The retrieved block on its own, exactly as plain_prompt places it before
    the current file. The packer counts this text against the budget."""
    return "\n".join(f"# file: {path}\n{_with_newline(text)}" for path, text in snippets)


def plain_prompt(snippets: list[tuple[str, str]], current_path: str, current_prefix: str) -> str:
    current = f"# file: {current_path}\n{current_prefix}"
    return render_snippets(snippets) + "\n" + current if snippets else current


def native_header(repo_name: str) -> str:
    """The first line of a native prompt. Not retrieved code, so not counted
    against the retrieved budget."""
    return f"{NATIVE_REPO}{repo_name}\n"


def render_snippets_native(snippets: list[tuple[str, str]]) -> str:
    """The retrieved block in Qwen's native format, exactly as native_prompt
    places it between the header and the current file."""
    return "".join(f"{NATIVE_FILE}{path}\n{_with_newline(text)}" for path, text in snippets)


def native_prompt(snippets: list[tuple[str, str]], repo_name: str, current_path: str,
                  current_prefix: str) -> str:
    return (native_header(repo_name) + render_snippets_native(snippets)
            + f"{NATIVE_FILE}{current_path}\n{current_prefix}")


def _with_newline(text: str) -> str:
    return text if text.endswith("\n") else text + "\n"


def backed_up_cursor(prompt: str, groundtruth: str) -> tuple[str, str]:
    """Split a CrossCodeEval task into (context, completion) with the cursor
    backed up by one character: the prompt's final "." moves into the
    completion, and the completion ends with a newline.

    Both models then score the same text with natural tokenisation, and the
    dot no longer merges across the boundary for names (Qwen writes ".diff"
    as one token). context + completion == prompt + groundtruth + "\n".
    """
    if not prompt.endswith("."):
        raise ValueError("prompt does not end with '.'; the backed-up cursor rule does not apply")
    return prompt[:-1], "." + groundtruth + "\n"
