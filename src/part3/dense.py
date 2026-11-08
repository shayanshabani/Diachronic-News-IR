"""
Part 3.2 - Dense retrieval with averaged word embeddings.

  emb(x) = sum_{t in x} w_t v_t / || sum_{t in x} w_t v_t ||,   s_emb(q,d) = cos(emb(q), emb(d))

over the tokens of x that are in the model's vocabulary (v_t = the model's raw
word vector). Two weightings:

  * "tfidf" (the required one): w_t = tf(t, x) * idf(t), idf computed on the
    collection with the BM25 idf of Appendix B (positive, also defined for query
    terms that never occur in the collection: df = 0).
  * "sif" (bonus; Arora, Liang & Ma, ICLR 2017): w_t = tf(t, x) * a / (a + p(t)),
    p(t) = the unigram probability of t in the collection (0 if unseen), the sum
    divided by the number of in-vocabulary tokens; then the projection on the
    first singular vector u of the document-embedding matrix ("common
    component") is removed from documents AND queries, and vectors are
    L2-normalised.

All document embeddings are computed at once as  X E  where X is the sparse
N x V' matrix of term weights (V' = collection terms the model knows) and E the
V' x 300 matrix of their vectors, and stacked in an N x 300 float32 matrix; a
batch of queries is then one matrix product.

A query (or document) none of whose tokens is in the model has no embedding: its
scores are all 0 and the dense run retrieves nothing for it.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD

from config import RANDOM_STATE, SIF_A
from part2.embeddings import gn_key
from part2.space import unit


class WordVectors:
    """A model's raw vectors behind one lookup function: exact key for our own
    models, the lookup rule of 2.4 (w, w.capitalize(), w.upper()) for GN."""

    def __init__(self, name: str, kv, case_lookup: bool = False, lookup=None):
        """lookup: optional function (kv, word) -> key or None that overrides the
        default (exact key, or gn_key when case_lookup is set)."""
        self.name, self.kv, self.case_lookup = name, kv, case_lookup
        self.lookup = lookup or (gn_key if case_lookup else None)
        self._cache = {}

    def index(self, word: str) -> int:
        """Row of `word` in kv.vectors, or -1 if the model does not know it."""
        i = self._cache.get(word)
        if i is None:
            key = self.lookup(self.kv, word) if self.lookup else (
                word if word in self.kv.key_to_index else None)
            i = self.kv.key_to_index[key] if key is not None else -1
            self._cache[word] = i
        return i

    def __contains__(self, word):
        return self.index(word) >= 0

    def vectors(self, rows) -> np.ndarray:
        rows = np.asarray(rows)
        order = np.argsort(rows)                 # sorted access is fast on mmap'ed GN
        out = np.empty((len(rows), self.kv.vector_size), np.float32)
        out[order] = self.kv.vectors[rows[order]]
        return out


def load_word_vectors(names) -> dict:
    from part2.embeddings import load_models
    kv = load_models()
    return {n: WordVectors(n, kv[n], case_lookup=(n == "GN")) for n in names}


class DenseIndex:
    def __init__(self, wv: WordVectors, bm25, weighting: str = "tfidf", sif_a: float = SIF_A):
        assert weighting in ("tfidf", "sif")
        self.wv, self.bm25, self.weighting, self.a = wv, bm25, weighting, sif_a
        self.p = bm25.cf / bm25.cf.sum()                       # unigram probabilities

        rows = np.array([wv.index(t) for t in bm25.terms])
        cols = np.flatnonzero(rows >= 0)                       # collection terms in the model
        self.n_terms, self.n_terms_known = len(rows), len(cols)
        tf = bm25.tf[:, cols]
        X = tf.multiply(self._term_weights(cols)[None, :]).tocsr()
        D = np.asarray(X @ wv.vectors(rows[cols]), dtype=np.float32)   # N x 300
        if weighting == "sif":
            n_tok = np.asarray(tf.sum(axis=1)).ravel()
            D /= np.maximum(n_tok, 1)[:, None]
            svd = TruncatedSVD(n_components=1, random_state=RANDOM_STATE).fit(D)
            self.u = svd.components_[0].astype(np.float32)
            D -= np.outer(D @ self.u, self.u)
        self.no_embedding_docs = int((np.abs(D).sum(axis=1) == 0).sum())
        self.D = unit(D)

    def _term_weights(self, cols) -> np.ndarray:
        if self.weighting == "tfidf":
            return self.bm25.idf[cols].astype(np.float32)
        return (self.a / (self.a + self.p[cols])).astype(np.float32)

    def _token_weight(self, token: str) -> float:
        j = self.bm25.vocab.get(token)
        if self.weighting == "tfidf":
            return float(self.bm25.idf_of(0 if j is None else self.bm25.df[j]))
        p = 0.0 if j is None else self.p[j]
        return self.a / (self.a + p)

    def encode_queries(self, queries_tokens) -> tuple:
        """(n_queries x 300 unit matrix, boolean mask 'has an embedding')."""
        Q = np.zeros((len(queries_tokens), self.wv.kv.vector_size), np.float32)
        for i, toks in enumerate(queries_tokens):
            known = [(t, c) for t, c in Counter(toks).items() if self.wv.index(t) >= 0]
            if not known:
                continue
            w = np.array([c * self._token_weight(t) for t, c in known], np.float32)
            V = self.wv.vectors([self.wv.index(t) for t, _ in known])
            q = w @ V
            if self.weighting == "sif":
                q /= sum(c for _, c in known)
                q -= (q @ self.u) * self.u
            Q[i] = q
        has = np.abs(Q).sum(axis=1) > 0
        return unit(Q), has

    def scores(self, Q: np.ndarray) -> np.ndarray:
        return Q @ self.D.T

    def memory_MB(self) -> float:
        return self.D.nbytes / 2**20


def oov_stats(wv: WordVectors, queries_tokens) -> dict:
    """3.2 report: fraction of query tokens the model does not know, fraction of
    queries with at least one such token, number of queries with no embedding."""
    n_tok = n_oov = n_any = n_none = 0
    missing = Counter()
    for toks in queries_tokens:
        oov = [t for t in toks if wv.index(t) < 0]
        missing.update(oov)
        n_tok += len(toks)
        n_oov += len(oov)
        n_any += bool(oov)
        n_none += len(oov) == len(toks)
    return {"query tokens": n_tok, "OOV token fraction": n_oov / n_tok,
            "queries with >=1 OOV token": n_any / len(queries_tokens),
            "queries with no embedding": n_none,
            "most frequent OOV tokens": ", ".join(f"{t} ({c})" for t, c in missing.most_common(8))}
