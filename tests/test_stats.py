"""Tests for rca.stats, against hand-worked values, scipy and statsmodels.

AI-written (Claude Code, 22 Dec 2026), disclosed in the AI-use log. CPU only.
"""

import math

import numpy as np
import pytest
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

from rca import stats


# --- bootstrap -----------------------------------------------------------------

def test_bootstrap_one_task_per_cluster_matches_scipy():
    x = np.random.default_rng(1).exponential(2.0, 60)
    got = stats.cluster_bootstrap(x, [f"r{i:02d}" for i in range(60)])
    ref = sps.bootstrap((x,), np.mean, n_resamples=10_000, method="percentile", rng=np.random.default_rng(5))
    assert got.estimate == pytest.approx(x.mean()) and got.n == got.clusters == 60
    assert got.low == pytest.approx(ref.confidence_interval.low, abs=0.05)
    assert got.high == pytest.approx(ref.confidence_interval.high, abs=0.05)


def test_bootstrap_resamples_whole_clusters():
    """20 clusters of 10 identical tasks carry the information of 20 tasks, not 200."""
    centre = np.random.default_rng(2).normal(0, 1, 20)
    x, c = np.repeat(centre, 10), np.repeat([f"r{i}" for i in range(20)], 10)
    clustered = stats.cluster_bootstrap(x, c)
    naive = stats.cluster_bootstrap(x, [str(i) for i in range(200)])
    ratio = (clustered.high - clustered.low) / (naive.high - naive.low)
    assert ratio == pytest.approx(math.sqrt(10), rel=0.1)


def test_bootstrap_covers_the_truth():
    rng, hits = np.random.default_rng(3), 0
    for i in range(200):
        sizes = rng.integers(1, 8, 60)
        c = np.repeat(np.arange(60), sizes)
        x = rng.normal(0, 1, 60)[c] + rng.normal(0, 1, len(c))
        iv = stats.cluster_bootstrap(x, c, n_boot=400, seed=i)
        hits += iv.low <= 0 <= iv.high
    assert 0.89 <= hits / 200 <= 0.98


def test_bootstrap_is_seeded_and_ignores_row_order():
    x, c = [1.0, 2.0, 5.0, 9.0], ["b", "a", "b", "c"]
    a = stats.cluster_bootstrap(x, c, 500)
    assert a == stats.cluster_bootstrap(x[::-1], c[::-1], 500) != stats.cluster_bootstrap(x, c, 500, seed=1)
    with pytest.raises(ValueError):
        stats.cluster_bootstrap([], [])


# --- tests -------------------------------------------------------------------------

@pytest.mark.parametrize("wins, losses", [(0, 0), (5, 0), (3, 3), (11, 4), (49, 1), (28, 20), (300, 260)])
def test_sign_test_matches_scipy(wins, losses):
    want = 1.0 if wins + losses == 0 else sps.binomtest(wins, wins + losses).pvalue
    assert stats.sign_test(wins, losses) == pytest.approx(want) == pytest.approx(stats.sign_test(losses, wins))


def test_holm_by_hand_and_against_statsmodels():
    assert stats.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
    p = np.random.default_rng(4).uniform(0, 0.3, 12)
    got = stats.holm({str(i): v for i, v in enumerate(p)})
    assert list(got.values()) == pytest.approx(list(multipletests(p, method="holm")[1]))


# --- retrieval ------------------------------------------------------------------------

def test_retrieval_metrics_by_hand():
    ranks = [2, 5]  # two of three relevant chunks were ranked
    assert [stats.hit_at_k(ranks, k) for k in (1, 2)] == [0, 1]
    assert stats.recall_at_k(ranks, 3, 5) == pytest.approx(2 / 3)
    assert stats.reciprocal_rank(ranks) == 0.5 and stats.reciprocal_rank([]) == 0
    best = 1 + 1 / math.log2(3) + 0.5
    assert stats.ndcg_at_k(ranks, 3, 10) == pytest.approx((1 / math.log2(3) + 1 / math.log2(6)) / best)
    assert stats.ndcg_at_k([1, 2], 2, 10) == pytest.approx(1) and stats.ndcg_at_k([1], 5, 1) == 1
    with pytest.raises(ValueError):
        stats.ndcg_at_k([], 0, 5)


# --- effects and regressions -------------------------------------------------------------

def make(cond, scores):
    """{task: row}; scores holds (em, bits) per task, two tasks per repository."""
    return {f"t{i:03d}": {"task_id": f"t{i:03d}", "repo_id": f"r{i // 2}", "condition": cond, "em": e,
                          "target_bits": {"bits": b}} for i, (e, b) in enumerate(scores)}


def test_paired_by_hand():
    a = make("none", [(False, 4.0), (False, 3.0), (True, 1.0), (False, 2.0)])
    b = make("bm25", [(True, 1.0), (True, 3.0), (False, 2.0), (False, 1.0)])
    p = stats.paired(a, b, 200)
    assert p["em_points"]["estimate"] == 25 and (p["em_gained"], p["em_lost"]) == (2, 1)
    assert p["bits_saved"]["estimate"] == 0.75 and p["bits_saved_median"] == 0.5
    assert (p["bits_lower"], p["bits_higher"]) == (2, 1) and p["bits_p"] == 1.0  # one tie dropped
    assert p["em_points"]["clusters"] == 2
    b.pop("t000")
    assert stats.paired(a, b, 200)["em_points"]["n"] == 3  # shared tasks only
    with pytest.raises(ValueError, match="two none rows"):
        stats.by_condition([a["t000"], a["t000"]])


def test_linear_interaction_equals_the_paired_difference():
    rng = np.random.default_rng(6)
    cells = [make(c, [(bool(rng.random() < p), rng.exponential(s)) for _ in range(80)])
             for c, p, s in (("none", 0.1, 7), ("oracle", 0.5, 1), ("none", 0.15, 6), ("oracle", 0.7, 0.5))]
    long = [{"repo_id": r["repo_id"], "model": i // 2, "context": i % 2, "em": r["em"], "bits": r["target_bits"]["bits"]}
            for i, cell in enumerate(cells) for r in cell.values()]
    got = stats.interaction((cells[0], cells[1]), (cells[2], cells[3]), 4000)
    bits, logit = stats.regress(long, "bits"), stats.regress(long, "em")
    b = bits["model_x_context"]
    assert -b["coef"] == pytest.approx(got["bits_saved"]["estimate"])  # bits fall, so the sign flips
    assert (-b["high"], -b["low"]) == pytest.approx((got["bits_saved"]["low"], got["bits_saved"]["high"]), abs=0.35)
    odds = lambda c: (lambda k: math.log(k / (80 - k)))(sum(r["em"] for r in c.values()))
    want = (odds(cells[3]) - odds(cells[2])) - (odds(cells[1]) - odds(cells[0]))
    assert logit["model_x_context"]["coef"] == pytest.approx(want, abs=1e-6)


# --- power ------------------------------------------------------------------------------

def test_power_matches_the_synopsis_rule_of_thumb_and_simulation():
    """About 2,000 tasks for 2 points at 10% discordant (synopsis, Parameters)."""
    assert stats.detectable_em_points(2000, 0.10) == pytest.approx(2.0, abs=0.05)
    n, disc = 1278, 0.2
    d = stats.detectable_em_points(n, disc) / 100
    rng = np.random.default_rng(7)
    k = rng.multinomial(n, [(disc + d) / 2, (disc - d) / 2, 1 - disc], 2000)
    z = (k[:, 0] - k[:, 1]) / np.sqrt(k[:, 0] + k[:, 1])
    assert (np.abs(z) > 1.96).mean() == pytest.approx(0.8, abs=0.03)


def test_design_effect_and_intraclass_correlation():
    assert stats.design_effect([4] * 10, 0.2) == pytest.approx(1.6)
    assert stats.design_effect([1] * 10, 0.9) == 1
    assert stats.design_effect([1, 9], 0.5) == pytest.approx(1 + (82 / 10 - 1) * 0.5)
    rng = np.random.default_rng(8)
    c = np.repeat(np.arange(400), 5)
    x = rng.normal(0, 1, 400)[c] + rng.normal(0, 2, 2000)  # 1 / (1 + 4)
    assert stats.intraclass_correlation(x, c) == pytest.approx(0.2, abs=0.05)
    assert stats.detectable_mean(100, 2.0) == pytest.approx(2.8016 * 0.2, abs=1e-3)
