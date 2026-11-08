"""
Part 3 - Correctness checks of the vectorised implementations against direct,
loop-based computations of the formulas (reported in the Part 3 report).

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import math
from collections import Counter

import numpy as np

from config import RANDOM_STATE


def check_bm25(bm25, docs_tokens, queries_tokens, n_queries=30, n_docs=200) -> dict:
    """Recompute s_bm25(q, d) from the token lists with the Appendix B formula
    and compare with the sparse matrix product (max absolute difference)."""
    rng = np.random.default_rng(RANDOM_STATE)
    qs = rng.choice(len(queries_tokens), min(n_queries, len(queries_tokens)), replace=False)
    S = bm25.scores([bm25.plain_weights(queries_tokens[i]) for i in qs])
    N, avgdl, k1, b = bm25.N, bm25.avgdl, bm25.k1, bm25.b
    max_diff, n_pairs = 0.0, 0
    for r, qi in enumerate(qs):
        top = np.argsort(-S[r])[:20]                       # include matching documents
        docs = np.concatenate([top, rng.choice(N, n_docs, replace=False)])
        for d in docs:
            tf, dl = Counter(docs_tokens[d]), len(docs_tokens[d])
            s = 0.0
            for t in set(queries_tokens[qi]):
                if tf[t] == 0:
                    continue
                df = bm25.df[bm25.vocab[t]]
                idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * dl / avgdl))
            max_diff = max(max_diff, abs(s - S[r, d]))
            n_pairs += 1
    return {"check": "BM25 matrix vs formula", "pairs": n_pairs, "max_abs_diff": max_diff}


def check_dense(dense, docs_tokens, n_docs=200) -> dict:
    """Recompute emb(d) token by token for random documents and compare with the
    rows of the stacked document matrix (max absolute difference)."""
    rng = np.random.default_rng(RANDOM_STATE)
    docs = rng.choice(len(docs_tokens), n_docs, replace=False)
    Q, has = dense.encode_queries([docs_tokens[d] for d in docs])   # same code path as queries
    # independent recomputation for the tf-idf weighting
    max_diff = float(np.abs(Q - dense.D[docs]).max())
    if dense.weighting == "tfidf":
        for j, d in enumerate(docs[:50]):
            v = np.zeros(dense.D.shape[1])
            for t, c in Counter(docs_tokens[d]).items():
                i = dense.wv.index(t)
                if i >= 0:
                    v += c * dense.bm25.idf[dense.bm25.vocab[t]] * dense.wv.kv.vectors[i]
            n = np.linalg.norm(v)
            if n > 0:
                max_diff = max(max_diff, float(np.abs(v / n - dense.D[d]).max()))
    return {"check": f"dense doc embeddings ({dense.wv.name}, {dense.weighting})",
            "pairs": n_docs, "max_abs_diff": max_diff}


def check_expansions(expansions, queries_tokens, bm25) -> dict:
    """Expansion terms must be collection terms and never a query word."""
    bad = sum(1 for exp, toks in zip(expansions, queries_tokens)
              for t, _ in exp if t in set(toks) or t not in bm25.vocab)
    n = sum(len(e) for e in expansions)
    return {"check": "QE terms in collection vocab, not in query", "pairs": n, "max_abs_diff": bad}
