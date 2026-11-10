"""
CS533 Assignment 1 - Mohammadshayan Shabani (22601496) - m.shabani@bilkent.edu.tr

Part 3.4: fusion of BM25 and dense. Candidates = BM25 top 100 + dense top 100,
both scores computed for every candidate. Linear fusion with min-max
normalisation over the candidates (alpha = 0, 0.1, ..., 1) and RRF with k = 60.
Ties are broken by the BM25 score, so queries without embedding fall back to BM25.
"""
import numpy as np

from config import RRF_K, TOP_K


def minmax(s: np.ndarray) -> np.ndarray:
    lo, hi = s.min(), s.max()
    return np.zeros_like(s) if hi == lo else (s - lo) / (hi - lo)


def _rank(cand, S, sb, se, k=TOP_K):
    order = np.lexsort((cand, -se, -sb, -S))[:k]
    return cand[order], S[order].astype(np.float32)


def fuse(bm25_row: np.ndarray, dense_row: np.ndarray, bm25_top: tuple, dense_top: tuple,
         alphas) -> tuple:
    """One query. bm25_row / dense_row: full score vectors over the collection;
    *_top: the (indices, scores) top-100 rankings of each ranker.
    Returns ({alpha: ranking}, rrf_ranking, candidate set size)."""
    b_idx, d_idx = bm25_top[0], dense_top[0]
    cand = np.union1d(b_idx, d_idx)
    sb, se = bm25_row[cand], dense_row[cand]
    nb, ne = minmax(sb), minmax(se)
    linear = {a: _rank(cand, a * nb + (1 - a) * ne, sb, se) for a in alphas}

    rrf = np.zeros(len(cand))
    for idx in (b_idx, d_idx):
        pos = np.searchsorted(cand, idx)                   # cand is sorted
        rrf[pos] += 1.0 / (RRF_K + np.arange(1, len(idx) + 1))
    return linear, _rank(cand, rrf, sb, se), len(cand)
