"""Statistics: paired effects, repository-clustered bootstrap, exact tests, Holm,
retrieval metrics, regressions and power.

AI-written (Claude Code, 22 Dec 2026), disclosed in the AI-use log.

Everything is paired: each task is seen under every condition and by every model,
so an effect is the mean of per-task differences. Tasks from one repository are
not independent, so intervals come from resampling whole repositories. The
bootstrap, the exact tests, Holm and the retrieval metrics are written here with
numpy; the tests check them against scipy and statsmodels. The regressions use
statsmodels, with standard errors clustered by repository.
"""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

Z_ALPHA = 1.959964  # two-sided 5%
Z_POWER = 0.841621  # 80% power


# ---------------------------------------------------------------- bootstrap

@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    n: int            # tasks
    clusters: int     # repositories

    def to_dict(self) -> dict:
        return asdict(self)


def cluster_bootstrap(values: Sequence[float], clusters: Sequence[str], n_boot: int = 10_000, seed: int = 0,
                      level: float = 0.95) -> Interval:
    """Mean of `values` with a percentile interval from resampling whole clusters.

    Each resample draws as many clusters as there are, with replacement, and
    takes the mean over all their tasks, so large repositories keep their
    weight. Clusters are sorted first, so the result does not depend on row order.
    """
    x = np.asarray(values, dtype=float)
    if len(x) != len(clusters) or not len(x):
        raise ValueError("values and clusters must be non-empty and of equal length")
    names, code = np.unique(np.asarray(clusters), return_inverse=True)
    k = len(names)
    sums, counts = np.bincount(code, weights=x, minlength=k), np.bincount(code, minlength=k)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(0, n_boot, 1000):  # in blocks, to bound memory
        draw = rng.integers(0, k, (min(1000, n_boot - i), k))
        means[i:i + len(draw)] = sums[draw].sum(1) / counts[draw].sum(1)
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(means, [tail, 100 - tail])
    return Interval(float(x.mean()), float(low), float(high), len(x), k)


# ---------------------------------------------------------------- tests

def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test, ties already dropped: P(a split at least this uneven | p = 1/2).

    On exact match, with wins and losses the discordant tasks, this is the
    exact McNemar test. It treats tasks as independent, so with several tasks
    per repository the clustered interval is the one to rely on.
    """
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def sign_flip_test(values: Sequence[float], clusters: Sequence[str], n_flips: int = 100_000, seed: int = 0) -> float:
    """Two-sided p-value that the mean of paired differences is zero, by flipping
    the sign of all of a cluster's differences together.

    Under the null hypothesis a repository's differences are as likely to have
    the opposite sign, whatever the dependence within it. The observed
    arrangement counts as one of the flips, so p is never zero.
    """
    x = np.asarray(values, dtype=float)
    code = np.unique(np.asarray(clusters), return_inverse=True)[1]
    sums = np.bincount(code, weights=x)
    seen = abs(sums.sum())
    rng, extreme, done = np.random.default_rng(seed), 0, 0
    while done < n_flips:
        m = min(5000, n_flips - done)
        signs = 2.0 * rng.integers(0, 2, (m, len(sums))) - 1
        extreme += int((np.abs(signs @ sums) >= seen * (1 - 1e-12)).sum())
        done += m
    return (extreme + 1) / (n_flips + 1)


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values: the i-th smallest of m is multiplied by m - i + 1,
    then made non-decreasing and capped at 1."""
    out, running = {}, 0.0
    order = sorted(p_values, key=p_values.get)
    for i, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * p_values[name]))
        out[name] = running
    return {name: out[name] for name in p_values}


# ---------------------------------------------------------------- retrieval

def hit_at_k(relevant_ranks: Sequence[int], k: int) -> float:
    """1 if any relevant chunk is in the top k (ranks start at 1)."""
    return float(any(r <= k for r in relevant_ranks))


def recall_at_k(relevant_ranks: Sequence[int], n_relevant: int, k: int) -> float:
    """Share of the relevant chunks that are in the top k."""
    if n_relevant < 1:
        raise ValueError("recall needs at least one relevant chunk")
    return sum(r <= k for r in relevant_ranks) / n_relevant


def reciprocal_rank(relevant_ranks: Sequence[int]) -> float:
    return 1 / min(relevant_ranks) if relevant_ranks else 0.0


def ndcg_at_k(relevant_ranks: Sequence[int], n_relevant: int, k: int) -> float:
    """nDCG with relevant / not relevant chunks: gain 1 / log2(rank + 1), over the best possible."""
    if n_relevant < 1:
        raise ValueError("nDCG needs at least one relevant chunk")
    gain = sum(1 / math.log2(r + 1) for r in relevant_ranks if r <= k)
    best = sum(1 / math.log2(r + 1) for r in range(1, min(n_relevant, k) + 1))
    return gain / best


# ---------------------------------------------------------------- effects from result rows

def by_condition(rows: list[dict]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for r in rows:
        cell = out.setdefault(r["condition"], {})
        if r["task_id"] in cell:
            raise ValueError(f"two {r['condition']} rows for {r['task_id']}")
        cell[r["task_id"]] = r
    return out


def em(row: dict) -> float:
    return 100.0 * row["em"]


def target_bits(row: dict) -> float:
    return row["target_bits"]["bits"]


def paired(a: dict[str, dict], b: dict[str, dict], n_boot: int = 10_000, seed: int = 0) -> dict:
    """`b` against `a` on the tasks they share: exact match gained (points) and bits saved on the target."""
    tasks = sorted(a.keys() & b.keys())
    if not tasks:
        raise ValueError("no shared tasks")
    repos = [a[t]["repo_id"] for t in tasks]
    gain = [em(b[t]) - em(a[t]) for t in tasks]
    saved = [target_bits(a[t]) - target_bits(b[t]) for t in tasks]
    return {
        "em_points": cluster_bootstrap(gain, repos, n_boot, seed).to_dict(),
        "em_gained": sum(g > 0 for g in gain), "em_lost": sum(g < 0 for g in gain),
        "em_p": sign_test(sum(g > 0 for g in gain), sum(g < 0 for g in gain)),
        "bits_saved": cluster_bootstrap(saved, repos, n_boot, seed).to_dict(),
        "bits_saved_median": float(np.median(saved)),
        "bits_lower": sum(s > 0 for s in saved), "bits_higher": sum(s < 0 for s in saved),
        "bits_p": sign_test(sum(s > 0 for s in saved), sum(s < 0 for s in saved)),
    }


def interaction(first: tuple[dict, dict], second: tuple[dict, dict], n_boot: int = 10_000, seed: int = 0) -> dict:
    """How much more the second model gains from context than the first (H3). Each
    argument is (rows without context, rows with it) for one model, by task."""
    tasks = sorted(first[0].keys() & first[1].keys() & second[0].keys() & second[1].keys())
    repos = [first[0][t]["repo_id"] for t in tasks]
    gain = lambda m, t: em(m[1][t]) - em(m[0][t])
    saved = lambda m, t: target_bits(m[0][t]) - target_bits(m[1][t])
    return {"em_points": cluster_bootstrap([gain(second, t) - gain(first, t) for t in tasks], repos, n_boot,
                                           seed).to_dict(),
            "bits_saved": cluster_bootstrap([saved(second, t) - saved(first, t) for t in tasks], repos, n_boot,
                                            seed).to_dict()}


# ---------------------------------------------------------------- regressions

def regress(rows: list[dict], outcome: str) -> dict:
    """outcome ~ model * context, standard errors clustered by repository.

    Rows hold repo_id, model (0 or 1), context (0 or 1) and the outcome: "em"
    (0 or 1, logistic regression, coefficients in log odds) or "bits" (linear).
    On a full paired design the linear interaction equals the mean paired
    difference of differences.
    """
    import statsmodels.api as sm

    y = np.array([float(r[outcome]) for r in rows])
    m, c = (np.array([float(r[k]) for r in rows]) for k in ("model", "context"))
    x = np.column_stack([np.ones(len(rows)), m, c, m * c])
    groups = np.unique([r["repo_id"] for r in rows], return_inverse=True)[1]
    family = sm.families.Binomial() if outcome == "em" else sm.families.Gaussian()
    fit = sm.GLM(y, x, family=family).fit(cov_type="cluster", cov_kwds={"groups": groups})
    names = ("intercept", "model", "context", "model_x_context")
    ci = fit.conf_int()
    return {n: {"coef": float(fit.params[i]), "se": float(fit.bse[i]), "low": float(ci[i][0]),
                "high": float(ci[i][1]), "p": float(fit.pvalues[i])} for i, n in enumerate(names)}


# ---------------------------------------------------------------- power

def design_effect(cluster_sizes: Sequence[int], icc: float) -> float:
    """How much clustering inflates the variance of a mean: 1 + (m - 1) * icc, with m the
    size-weighted mean cluster size, which allows for unequal clusters."""
    s = np.asarray(cluster_sizes, dtype=float)
    return 1 + ((s ** 2).sum() / s.sum() - 1) * icc


def detectable_em_points(n: int, discordant: float, deff: float = 1.0) -> float:
    """Smallest exact-match difference (points) found with 80% power at the 5%
    level, when `discordant` is the share of tasks scored differently (normal
    approximation to McNemar's test)."""
    n_eff = n / deff
    d = (Z_ALPHA + Z_POWER) * math.sqrt(discordant / n_eff)
    for _ in range(50):  # the variance under the alternative is discordant - d^2
        d = (Z_ALPHA * math.sqrt(discordant) + Z_POWER * math.sqrt(max(discordant - d * d, 0))) / math.sqrt(n_eff)
    return 100 * min(d, discordant)


def detectable_mean(n: int, sd: float, deff: float = 1.0) -> float:
    """The same for a mean of paired differences with standard deviation `sd`."""
    return (Z_ALPHA + Z_POWER) * sd * math.sqrt(deff / n)


def intraclass_correlation(values: Sequence[float], clusters: Sequence[str]) -> float:
    """One-way ANOVA estimate of the share of variance between clusters (can be below 0)."""
    x = np.asarray(values, dtype=float)
    names, code = np.unique(np.asarray(clusters), return_inverse=True)
    k, n = len(names), len(x)
    size = np.bincount(code)
    if k < 2 or n == k:
        raise ValueError("needs at least two clusters and one with several members")
    means = np.bincount(code, weights=x) / size
    between = (size * (means - x.mean()) ** 2).sum() / (k - 1)
    within = ((x - means[code]) ** 2).sum() / (n - k)
    m0 = (n - (size ** 2).sum() / n) / (k - 1)
    total = between + (m0 - 1) * within
    return float((between - within) / total) if total else 0.0
