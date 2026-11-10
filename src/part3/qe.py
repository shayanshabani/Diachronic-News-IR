"""
CS533 Assignment 1 - Mohammadshayan Shabani (22601496) - m.shabani@bilkent.edu.tr

Part 3.3: query expansion. The centroid of the (unit) vectors of the query
words is compared with all collection words the model knows, the m closest
(not query words) are added with weight lambda * cos, and the expanded query is
scored with weighted BM25. The top 20 are found once; m = 5 and 10 are prefixes.
"""
import numpy as np

from config import QE_M, QUERY_BATCH
from part2.space import unit


class Expander:
    def __init__(self, wv, bm25):
        self.wv, self.bm25 = wv, bm25
        rows = np.array([wv.index(t) for t in bm25.terms])
        keep = np.flatnonzero(rows >= 0)
        self.cand_terms = bm25.terms[keep]                      # collection words the model knows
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
