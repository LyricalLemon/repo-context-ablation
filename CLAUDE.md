<!-- AI-written (Claude Code, 9 Dec 2026; refreshed 18, 21 and 22 Dec 2026), reviewed by Noah Dias; disclosed in the AI-use log. -->

# CLAUDE.md

COM3001 final year project (University of Surrey): a controlled ablation of repository-level retrieval for code completion, measured by exact match and per-token surprisal on Qwen2.5-Coder-7B (code) and Qwen2.5-7B base (general), which share a tokeniser. Gemma 4 E4B was the general model until 22 Dec 2026 and stays as secondary evidence from the pilot. Hypotheses H1 to H4 follow the synopsis (H1 graph expansion, H2 token classes, H3 general vs code model, H4 memorisation).

**Direction (Noah, 22 Dec 2026):** follow Dr Diptesh Kanojia's synopsis feedback: a core design for H1 to H4 first, and the 48-way factorial only as a stretch goal. The supervisor, Dany Varghese, leaves in mid-January 2027.

Full context lives outside the repository: `$FYP/build_brief.md` (practical facts), `$FYP/synopsis.docx` (research design) and `$FYP/logs/daily/` (decisions with reasons, newest last). Read the latest daily log before starting work. `$FYP` is `/vol/research/Noah_Dias_FYP`.

## How we work

- Claude writes the code; Noah reviews every plan and every diff. Use plan mode, and ask pointed questions where a decision is open, explaining why each choice is made.
- **Noah commits and pushes, from his own terminal.** The GitHub key has a passphrase, which Claude's shell can't type. Write each commit message to `.git/msg-<step>.txt` for `git commit -F`; never paste long multi-line messages into the terminal.
- Update the day's log, `$FYP/logs/daily/YYYY-MM-DD.md`, during the session: work done, numbers, decisions and who made them, problems, open items, and the dissertation chapter each item feeds.
- Python only, UK English. Label every command block with its device: **Laptop** (Windows, PowerShell), **Lab machine** (bash) or **Browser**.
- Don't invent facts about libraries, models or papers. Say what was checked and what wasn't.

## Machines and environment

- One working copy of the repository, at `~/repo-context-ablation` on the shared home folder. Don't run git from two machines at once.
- **Model runs need a 20 GB card: otter133 to otter162 (otter142 so far).** otter01 to otter132 have 16 GB, so on those (including otter42) do CPU work only. Check `hostname` before loading a model.
- Environment: `rca` alias (activates `$FYP/envs/rca` and changes to the repository). The lab image aliases `python` to the system Python; `rca` removes that alias, and `python3` also works.
- Storage: code here (home, 25 GB quota); weights (`HF_HOME`), venv, data, indexes and run outputs on `$FYP` (100 GB, budget by `df`).
- Models load from the local cache only, at pinned revisions in `rca.models.MODELS` (`gemma`, `qwen`, `qwen_base`). Loading takes about 2 minutes, so load once per run.

## Tests

```bash
python -m pytest                                    # all 349 tests (lab machine)
python -m pytest -m "not tokenizers and not data"   # 322 tests needing neither cached tokenisers nor $FYP/data
```

`bm25s` (in `requirements-dev.txt`) is a test-only reference for BM25; the pipeline must never import it.

## Layout

`src/rca/` (installed editable as package `rca`):

| Module | What it does |
|---|---|
| `repo.py` | Reads a repository's `.py` files into `{path: text}`, the input every component takes |
| `chunking.py` | Fixed-window chunks (20 lines, stride 10) |
| `bm25.py` | Code tokeniser and Okapi BM25 from scratch (Lucene IDF, k1 1.2, b 0.75) |
| `symbols.py` | Static `ast` definition finder: oracle text and which chunks are relevant for recall@k |
| `graph.py` | Graph expansion for H1: from names near the cursor to their definitions in other files. Sees the prefix only |
| `packer.py` | Greedy best-first packing to a token budget, counted on the rendered text |
| `conditions.py` | Builds the none, random, bm25 and oracle prompts for a task; pilot: oracle_first / oracle_last and native-format rows; main study: `bm25_graph` and `usage` (name-only control) |
| `prompt.py` | Plain prompt format (`# file: <path>` headers), Qwen's native format (`<\|repo_name\|>`, `<\|file_sep\|>`), and `backed_up_cursor` |
| `surprisal.py` | Teacher-forced surprisal per token, with the boundary and straddle rules |
| `generation.py` | Greedy next line and exact match; can stop at the first newline |
| `cached.py` | Reads a context once and reuses its KV cache for scoring and generation (Qwen only) |
| `labels.py` | Class of each completion token for H2: keyword, punctuation, local, cross-file, external, unresolved, literal, comment, layout |
| `stats.py` | Repository-clustered bootstrap, sign and sign-flip tests, Holm, retrieval metrics, regressions, power |
| `design.py` | Reads `configs/main_design.toml` and runs its H1 to H3 tests |
| `models.py` | Pinned model registry and loaders; `tokenizer_fingerprint` and `same_tokenizer` compare tokeniser files |
| `mvp.py` | Per-row scoring (surprisal, greedy generation, exact match), resuming and the summary, for MVP and pilot runs |
| `gates.py` | Pilot gates: applies the margins in `configs/pilot_gates.toml` |
| `runlog.py` | Run folders under `$FYP/runs/<experiment>/` with `meta.json` and JSONL; `committed_file` |
| `sampling.py` | One task per repository, repositories drawn uniformly, optionally excluding repositories |
| `data/cceval.py` | Fetches CrossCodeEval repositories at pinned commits and verifies tasks |
| `hello.py` | Hello COM3001 tasks (`configs/hello.toml`) |

`scripts/`, in pipeline order: `fetch_cceval.py` → `find_definitions.py` → `sample_tasks.py` → `build_prompts.py` → `run_mvp.py` (GPU) → `check_gates.py` (pilot). The main study uses `make_main_set.py` instead of `sample_tasks.py`, then `label_tokens.py` and `check_hypotheses.py` after the runs. `analyse_runs.py` gives paired effects for any run, and `compare_runs.py` checks a rerun against an earlier run. The pilot uses `sample_tasks.py --gates configs/pilot_gates.toml`, which refuses to draw before the margins are committed. `check_models.py` and `hello_com3001.py` are setup checks; `probe.py` is the throwaway feasibility probe. Each script's docstring gives its usage and outputs. Outputs go to `$FYP/data/cceval/`, and scripts refuse to overwrite without `--force`.

## Rules that are easy to break

- **The 1,278 unseen CrossCodeEval tasks are not for development.** Develop on the 100 MVP and pilot tasks only. `configs/main_design.toml` was made final on 22 Dec 2026. Don't change it once a main prompt has been scored; a later change is a deviation to report.
- **The graph never sees the target name or the current file.** `usage` and `oracle` do use the target name, so they are controls and not retrievers.
- Runner defaults changed on 22 Dec: stop at the newline, reuse the context, no benchmark cursor. The MVP and pilot runs match `--standard-cursor --full-generation --no-shared-context`. The new defaults passed the GPU check on 22 Dec (`runs/m5check/`): the same first lines and EM as the pilot on 200 rows per model, bits within 0.36, 0.89 s per row. Don't mix rows from the two settings in one comparison of bits.
- **Measured line:** the cursor is backed up one character, so the context is the prompt without its final dot and the measured line is `.` + ground truth + newline, for both generation and surprisal. Use `rca.prompt.backed_up_cursor`; don't reimplement it.
- **Equal budgets:** every condition gets the same retrieved-token budget (MVP: 2,048 retrieved, prefix cut to 2,048). Count tokens on the rendered text, as the packer does. Never compare settings at unequal budgets.
- The current file is never in the retrieval index, because the rest of it contains the answer.
- Random context leaves out chunks that hold the definition, and chunks whose text or path mentions the target name (9 Dec). The oracle-position filler follows the same rules.
- Pilot prompts: one plain file serves both models (budget counted with Qwen's tokeniser; Gemma's counts in `tokens_by_model`, about 4 to 37% higher for the same text); the native file is Qwen only and re-renders the plain rows' snippets. `for_models` in the prompts meta says which models may run a file. Another model may run it only if `same_tokenizer` holds and every context recounts to the file's number (`rca.mvp.check_shared_counts`); `qwen_base` runs the Qwen files this way.
- Surprisal: use `logits_to_keep` and `log_softmax` in float64 on the kept rows (both checked 20 Nov). Gemma adds `<bos>`; Qwen (Coder and base) adds no start token.
- Cross-model comparisons use summed bits over a whole identifier, never per-token figures. The span rule across tokenisers is still open.
- Every run records config, model, revision, seed, git commit and host through `rca.runlog`.
- Data ethics: `.py` files only at a fixed commit, no git history, no author names or emails, permissive licences only. Never commit data, weights, logs, tokens or `runs/` (see `.gitignore`).

## Pipeline boundaries

The pipeline (BM25, symbol graph, packer, token labels, statistics) is research code and is written here, not taken from a library. The libraries allowed are tree-sitter or `ast` for parsing, transformers for the models, and numpy, scipy and statsmodels for statistics. Code-navigation tools used by Claude must never feed the pipeline's symbol graph, oracle or retrieval.
