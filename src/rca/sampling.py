"""Task sampling: one task per repository.

AI-written (Claude Code, 26 Nov 2026), disclosed in the AI-use log.

Repositories are drawn first, uniformly, then one task uniformly within each,
so a repository with many tasks is no more likely to enter than one with a
single task. Repository and task IDs are sorted before each draw, so the
result depends only on the seed and the set of rows, not on their order.
"""

import collections
import random


def sample_one_per_repo(rows: list[dict], n: int, seed: int,
                        repo_key: str = "repo_id", task_key: str = "task_id") -> list[dict]:
    """Draw `n` rows from `n` distinct repositories, in draw order."""
    by_repo = collections.defaultdict(list)
    for row in rows:
        by_repo[row[repo_key]].append(row)
    if len(by_repo) < n:
        raise ValueError(f"only {len(by_repo)} repositories are eligible; cannot draw {n}")
    rng = random.Random(seed)
    repos = rng.sample(sorted(by_repo), n)
    return [rng.choice(sorted(by_repo[r], key=lambda row: row[task_key])) for r in repos]
