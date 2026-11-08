"""
Part 4 - Paired randomisation (permutation) test, Appendix B / Smucker et al. 2007.

For systems A and B with per-query scores a_i, b_i: d_i = a_i - b_i and
t = |mean(d)|. Repeat 10,000 times: flip the sign of each d_i independently with
probability 1/2 and recompute |mean|. The two-sided p-value is the fraction of
repetitions whose value is >= t.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import numpy as np
from scipy.stats import ttest_rel

from config import N_PERMUTATIONS, RANDOM_STATE


def randomisation_test(a, b, n: int = N_PERMUTATIONS, seed: int = RANDOM_STATE) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    if not np.any(d):
        return 1.0
    t = abs(d.mean())
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for s in range(0, n, 1000):                      # chunks keep memory small
        signs = rng.choice((-1.0, 1.0), size=(min(1000, n - s), len(d)))
        out[s:s + len(signs)] = np.abs(signs @ d) / len(d)
    return float(np.mean(out >= t - 1e-12))          # tolerance for float round-off


def unpaired_permutation_test(x, y, n: int = N_PERMUTATIONS, seed: int = RANDOM_STATE) -> float:
    """Two-sided test of mean(x) == mean(y) for two independent groups (used to
    compare an effect between two disjoint query subsets, Part 4.5)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    t = abs(x.mean() - y.mean())
    pooled = np.concatenate([x, y])
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n):
        p = rng.permutation(pooled)
        cnt += abs(p[:len(x)].mean() - p[len(x):].mean()) >= t - 1e-12
    return cnt / n


def paired_t(a, b) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    return 1.0 if not np.any(d) else float(ttest_rel(a, b).pvalue)
