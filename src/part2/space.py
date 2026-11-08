"""
A small, explicit "vector space" abstraction used by all Part 2 analyses.

A `Space` is a list of words plus a matrix of their LENGTH-NORMALISED vectors,
so cosine similarity is a dot product and nearest-neighbour search over a
restricted candidate set (e.g. "only M1's vocabulary", "only words seen >= 10
times in P2") is a single matrix product. Keeping the candidate set explicit is
what makes neighbour lists of different models comparable.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
from collections import Counter

import numpy as np
import pandas as pd

from part1.corpora import corpus_path
from config import MODEL_DIR
from utils import log


def unit(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation (zero rows stay zero)."""
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.where(norms == 0, 1, norms)


class Space:
    """words[i] <-> vectors[i] (unit length)."""

    def __init__(self, words, vectors):
        self.words = list(words)
        self.vectors = unit(vectors)
        self.index = {w: i for i, w in enumerate(self.words)}

    # -- construction ------------------------------------------------------
    @classmethod
    def from_kv(cls, kv, words=None):
        """Space over a gensim KeyedVectors (all its words, or `words` in kv)."""
        words = kv.index_to_key if words is None else [w for w in words if w in kv.key_to_index]
        return cls(words, kv[words])

    @classmethod
    def from_gn(cls, gn, words, lookup):
        """Space whose words are OUR tokens and whose vectors are GN[lookup(w)];
        tokens that the lookup rule cannot find in GN are left out."""
        keys = [(w, lookup(gn, w)) for w in words]
        keys = [(w, k) for w, k in keys if k is not None]
        return cls([w for w, _ in keys], gn[[k for _, k in keys]])

    def restrict(self, words):
        """Sub-space with only the given words (in the given order)."""
        idx = [self.index[w] for w in words if w in self.index]
        return Space([self.words[i] for i in idx], self.vectors[idx])

    def transform(self, R: np.ndarray):
        """Apply a linear map (e.g. the Procrustes rotation) to every vector."""
        return Space(self.words, self.vectors @ R)

    # -- access ------------------------------------------------------------
    def __contains__(self, w):
        return w in self.index

    def __len__(self):
        return len(self.words)

    def __getitem__(self, w) -> np.ndarray:
        return self.vectors[self.index[w]]

    # -- neighbours ----------------------------------------------------------
    def nearest(self, query: np.ndarray, k: int, exclude=()) -> list:
        """The k candidate words with the highest cosine to `query`
        (a vector of any length), skipping the words in `exclude`.
        Returns [(word, cosine), ...]."""
        q = unit(query.reshape(1, -1))[0]
        sims = self.vectors @ q
        excl = [self.index[w] for w in exclude if w in self.index]
        sims[excl] = -np.inf
        top = np.argpartition(-sims, k)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.words[i], float(sims[i])) for i in top]

    def nearest_words(self, query, k, exclude=()) -> list:
        return [w for w, _ in self.nearest(query, k, exclude)]

    def neighbour_sets(self, words, k: int, query_space=None, batch: int = 2000) -> dict:
        """Batched k-NN for many words at once: {w: [k neighbours]}. The query
        vector of w is taken from `query_space` (default: self) and w itself is
        excluded from its own neighbours."""
        qs = query_space or self
        words = [w for w in words if w in qs]
        out = {}
        for s in range(0, len(words), batch):
            chunk = words[s:s + batch]
            sims = np.stack([qs[w] for w in chunk]) @ self.vectors.T
            for r, w in enumerate(chunk):
                if w in self.index:
                    sims[r, self.index[w]] = -np.inf
            top = np.argpartition(-sims, k, axis=1)[:, :k]
            for r, w in enumerate(chunk):
                t = top[r][np.argsort(-sims[r, top[r]])]
                out[w] = [self.words[i] for i in t]
        return out


def nn_overlap(a: list, b: list) -> float:
    """NN@k = |A ∩ B| / k."""
    return len(set(a) & set(b)) / len(a)


# ---------------------------------------------------------------------------
# Raw corpus frequencies (also of words below min_count, which the Word2Vec
# vocabulary does not keep). Cached because counting 76M tokens takes ~30 s.
# ---------------------------------------------------------------------------
def corpus_counts(period: str) -> pd.Series:
    cache = MODEL_DIR / f"counts_{period}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)["count"]
    log(f"Counting tokens of corpus_{period}.txt ...")
    c = Counter()
    with open(corpus_path(period), encoding="utf-8") as f:
        for line in f:
            c.update(line.split())
    s = pd.Series(c, name="count").sort_values(ascending=False)
    s.to_frame().to_parquet(cache)
    return s
