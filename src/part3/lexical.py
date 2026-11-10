"""
CS533 Assignment 1 - Mohammadshayan Shabani (22601496) - m.shabani@bilkent.edu.tr

Part 3.1: TF-IDF (sklearn, sublinear tf, cosine) and BM25 with k1 = 1.2,
b = 0.75 and the idf of Appendix B, ln(1 + (N - df + 0.5) / (df + 0.5)).
All BM25(t, d) values are stored in one sparse matrix, so scoring a batch of
queries is a single sparse product. Each distinct query term has weight 1.
"""
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from config import BM25_B, BM25_K1


def identity(tokens):
    """'Analyser' for already-tokenised input: our own tokeniser has been applied
    to documents and queries before (part3/data.py)."""
    return tokens


class BM25Index:
    def __init__(self, docs_tokens, k1: float = BM25_K1, b: float = BM25_B):
        self.k1, self.b = k1, b
        cv = CountVectorizer(analyzer=identity, lowercase=False, dtype=np.float32)
        tf = cv.fit_transform(docs_tokens).tocsr()             # N x V raw counts
        self.vocab = cv.vocabulary_                             # term -> column
        self.terms = cv.get_feature_names_out()
        self.N = tf.shape[0]
        self.df = np.diff(tf.tocsc().indptr).astype(np.int64)  # docs containing t
        self.cf = np.asarray(tf.sum(axis=0)).ravel()           # collection frequency
        self.doc_len = np.asarray(tf.sum(axis=1)).ravel()      # |d|
        self.avgdl = float(self.doc_len.mean())
        self.idf = self.idf_of(self.df)
        self.tf = tf                                            # kept for dense encoders

        # W[d, t] = BM25(t, d), computed on the non-zeros of tf only
        rows = np.repeat(np.arange(self.N), np.diff(tf.indptr))
        t = tf.data
        norm = k1 * (1 - b + b * self.doc_len[rows] / self.avgdl)
        data = self.idf[tf.indices] * t * (k1 + 1) / (t + norm)
        W = sp.csr_matrix((data.astype(np.float32), tf.indices, tf.indptr), shape=tf.shape)
        self.WT = W.T.tocsr()                                   # V x N (scores = Q @ WT)

    def idf_of(self, df):
        """Appendix B idf; works for unseen terms too (df = 0)."""
        df = np.asarray(df, dtype=np.float64)
        return np.log(1.0 + (self.N - df + 0.5) / (df + 0.5))

    def query_matrix(self, weighted_queries) -> sp.csr_matrix:
        """weighted_queries: list of {term: weight}. Terms not in the collection
        vocabulary cannot match anything and are dropped."""
        rows, cols, vals = [], [], []
        for i, q in enumerate(weighted_queries):
            for term, w in q.items():
                j = self.vocab.get(term)
                if j is not None:
                    rows.append(i), cols.append(j), vals.append(w)
        return sp.csr_matrix((np.asarray(vals, np.float32), (rows, cols)),
                             shape=(len(weighted_queries), len(self.vocab)))

    @staticmethod
    def plain_weights(tokens) -> dict:
        """w_t = 1 for every distinct query term."""
        return {t: 1.0 for t in dict.fromkeys(tokens)}

    def scores(self, weighted_queries) -> np.ndarray:
        """Dense (n_queries x N) BM25 score matrix."""
        return (self.query_matrix(weighted_queries) @ self.WT).toarray()

    def memory_MB(self) -> float:
        m = self.WT
        return (m.data.nbytes + m.indices.nbytes + m.indptr.nbytes) / 2**20


class TfidfIndex:
    """s(q, d) = cos(tfidf(q), tfidf(d)) with scikit-learn's TfidfVectorizer
    (sublinear_tf=True, default smooth idf and L2 normalisation), fed with our
    own tokens through the identity analyser."""

    def __init__(self, docs_tokens):
        self.vec = TfidfVectorizer(analyzer=identity, lowercase=False,
                                   sublinear_tf=True, dtype=np.float32)
        self.DT = self.vec.fit_transform(docs_tokens).T.tocsr()   # V x N, rows unit

    def scores(self, queries_tokens) -> np.ndarray:
        Q = self.vec.transform(queries_tokens)                     # unit rows
        return (Q @ self.DT).toarray()

    def memory_MB(self) -> float:
        m = self.DT
        return (m.data.nbytes + m.indices.nbytes + m.indptr.nbytes) / 2**20
