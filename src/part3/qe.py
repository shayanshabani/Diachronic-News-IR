"""
Part 3.3 - Embedding-based query expansion (QE) with weighted BM25.

For a query q:
  c      = centroid of the unit vectors of q's in-vocabulary terms (distinct terms)
  E_m(q) = the m words with the highest cos(v_e, c), searched ONLY among the
           collection vocabulary (terms of the BM25 index the model knows; for GN
           through the lookup rule of 2.4, which also handles GN's capitalised
           entries and keeps its phrases out), excluding q's own words.
  q'     = original terms with weight 1  +  each e in E_m(q) with weight lambda * cos(v_e, c)
  s(q', d) = sum_{t in q'} w_t BM25(t, d)

The top-20 neighbours are computed once per query; the expansions for m = 5 and
10 are their prefixes (same centroid, same order), so the (m, lambda) grid costs
one neighbour search. A query with no in-vocabulary term is not expanded (plain
BM25).

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import numpy as np

from config import QE_M, QUERY_BATCH
from part2.space import unit


class Expander:
    def __init__(self, wv, bm25):
        self.wv, self.bm25 = wv, bm25
        rows = np.array([wv.index(t) for t in bm25.terms])
        keep = np.flatnonzero(rows >= 0)
        self.cand_terms = bm25.terms[keep]                      # collection vocab ∩ model
        self.C = unit(wv.vectors(rows[keep]))                   # their unit vectors

    def expand(self, queries_tokens, m: int = max(QE_M)) -> list:
        """For each query, [(term, cos), ...] of length <= m (best first)."""
        cents, valid = [], []
        for toks in queries_tokens:
            idx = [self.wv.index(t) for t in dict.fromkeys(toks) if self.wv.index(t) >= 0]
            if idx:
                c = unit(self.wv.vectors(idx)).mean(axis=0)
                cents.append(c / np.linalg.norm(c))
                valid.append(True)
            else:
                cents.append(np.zeros(self.C.shape[1], np.float32))
                valid.append(False)
        cents = np.asarray(cents, np.float32)
        out = []
        for s in range(0, len(cents), QUERY_BATCH):
            sims = cents[s:s + QUERY_BATCH] @ self.C.T                     # cos(v_e, c)
            for r, sim in enumerate(sims):
                i = s + r
                if not valid[i]:
                    out.append([])
                    continue
                own = set(queries_tokens[i])
                k = min(m + len(own), len(sim) - 1)                       # room for exclusions
                top = np.argpartition(-sim, k)[:k]
                top = top[np.lexsort((top, -sim[top]))]
                exp = [(self.cand_terms[j], float(sim[j])) for j in top
                       if self.cand_terms[j] not in own][:m]
                out.append(exp)
        return out


def expanded_weights(tokens, expansion, m: int, lam: float) -> dict:
    """Term weights of q': 1 for original terms, lambda * cos for the first m
    expansion terms."""
    w = {t: 1.0 for t in dict.fromkeys(tokens)}
    for term, cos in expansion[:m]:
        w[term] = lam * cos
    return w
