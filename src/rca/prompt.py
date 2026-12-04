"""Plain prompt format shared by both models.

AI-written (Claude Code, 20 Nov 2026), disclosed in the AI-use log.

Each file is introduced by a "# file: <path>" comment line. Retrieved files
come first, then the current file up to the cursor. Qwen's native
<|repo_name|> / <|file_sep|> format is a pilot comparison, not used here.

render_snippets (added 4 Dec 2026, also AI-written) is the retrieved block
alone, so the packer counts exactly what the prompt holds.

backed_up_cursor (added 26 Nov 2026, also AI-written) holds the measured-line
rule decided on 22 Nov: the cursor is backed up by one character, so the
measured line is "." + ground truth + newline.
"""


def render_snippets(snippets: list[tuple[str, str]]) -> str:
    """The retrieved block on its own, exactly as plain_prompt places it before
    the current file. The packer counts this text against the budget."""
    return "\n".join(f"# file: {path}\n{_with_newline(text)}" for path, text in snippets)


def plain_prompt(snippets: list[tuple[str, str]], current_path: str, current_prefix: str) -> str:
    current = f"# file: {current_path}\n{current_prefix}"
    return render_snippets(snippets) + "\n" + current if snippets else current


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
