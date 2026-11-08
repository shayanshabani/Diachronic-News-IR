"""
Part 3.4 - Hybrid retrieval: BM25 + dense.

Candidates D_q = BM25 top-100  ∪  dense top-100. Both scores are computed for
every candidate (exactly: each candidate's full BM25 and cosine score, not only
for the candidates a ranker retrieved itself). Then

  (a) linear fusion:  S = alpha * s^_bm25 + (1 - alpha) * s^_emb,   alpha in {0, 0.1, ..., 1}
      with min-max normalisation over D_q (Appendix B; s^ = 0 if all candidates
      have the same score, e.g. the dense score of a query without embedding);
  (b) RRF:            S = sum_r 1 / (60 + rank_r(d)),  r in {bm25, emb}, a ranker
      contributing nothing for a document outside its own top 100.

Ties are broken by the BM25 score, then the dense score, then the document
index, so a query without embedding falls back exactly to the BM25 ranking.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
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
