"""
Part 2.5 - Measuring semantic drift between P1 and P2.

For a word w (in M1, M2 and M2s):
  (a) cos_cont(w)  = cos(M1[w], M2[w])           M2 was initialised from M1, so
                                                 the two spaces share coordinates.
  (b) cos_align(w) = cos(M1[w], M2s[w] R)        R = orthogonal Procrustes map
                                                 M2s -> M1 fitted on the 20,000
                                                 most frequent M1 words that are
                                                 also in M2s (unit vectors).
  (c) NN@10(w)     = |N10_M1(w) ∩ N10_M2(w)| / 10   alignment-free.

Neighbour candidate sets (an explicit modelling choice, see report):
  * M1 neighbours are searched among M1's vocabulary (words seen >= 10 times in P1);
  * M2 / M2s neighbours are searched among the words seen >= 10 times in P2
    (= M2s's vocabulary). M2 also contains the M1 words that (almost) never occur
    in P2; their vectors were never updated during continued training, so they
    are "stale" P1 vectors and would only add P1 neighbours to an M2 list.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr

from config import CONTROL_WORDS, DRIFT_CANDIDATES, N_ANCHORS, NN_K, OWN_WORDS, RANDOM_STATE
from part2.space import Space, nn_overlap

MEASURES = ["cos_cont", "cos_align", "nn10"]


# ---------------------------------------------------------------------------
# Orthogonal Procrustes (Appendix B)
# ---------------------------------------------------------------------------
def fit_procrustes(m1: Space, m2s: Space, n_anchors: int = N_ANCHORS):
    """R minimising ||A R - B||_F with R orthogonal, where the rows of A / B are
    the unit M2s / M1 vectors of the n_anchors most frequent M1 words that are
    also in M2s. (M1's words are stored in decreasing frequency order.)"""
    anchors = [w for w in m1.words if w in m2s][:n_anchors]
    A = np.stack([m2s[w] for w in anchors])
    B = np.stack([m1[w] for w in anchors])
    R, _ = orthogonal_procrustes(A, B)
    stats = {
        "n_anchors": len(anchors),
        "least_frequent_anchor": anchors[-1],
        "anchor_mean_cos_before": float(np.mean(np.sum(A * B, axis=1))),
        "anchor_mean_cos_after": float(np.mean(np.sum((A @ R) * B, axis=1))),
        "R_orthogonality_error": float(np.abs(R.T @ R - np.eye(R.shape[0])).max()),
    }
    return R.astype(np.float32), stats


# ---------------------------------------------------------------------------
# Target words
# ---------------------------------------------------------------------------
def target_words() -> pd.DataFrame:
    rows = [(w, "drift candidate") for w in DRIFT_CANDIDATES]
    rows += [(w, "control") for w in CONTROL_WORDS]
    rows += [(w, "own") for w in OWN_WORDS]
    return pd.DataFrame(rows, columns=["word", "group"])


class DriftAnalysis:
    """Holds the spaces needed for 2.5 and computes the three measures."""

    def __init__(self, m1: Space, m2: Space, m2s: Space, R: np.ndarray, counts: dict):
        self.m1, self.m2, self.m2s = m1, m2, m2s
        self.m2s_al = m2s.transform(R)                # M2s[w] R, in M1 coordinates
        self.p2_vocab = m2s.words                     # words seen >= 10x in P2
        # neighbour candidate spaces (see module docstring)
        self.m2_cand = m2.restrict(self.p2_vocab)
        self.counts = counts                          # {"P1": Series, "P2": Series}

    def neighbours(self, model: str, words, k: int = NN_K) -> dict:
        if model == "M1":
            return self.m1.neighbour_sets(words, k)
        if model == "M2":
            return self.m2_cand.neighbour_sets(words, k, query_space=self.m2)
        if model == "M2s":
            return self.m2s.neighbour_sets(words, k)
        raise ValueError(model)

    def measures(self, words) -> pd.DataFrame:
        """The three drift measures (+ NN@10 between M1 and M2s, and the
        frequencies) for the words that are in M1, M2 and M2s."""
        words = [w for w in words if w in self.m1 and w in self.m2s]
        n1, n2, n2s = (self.neighbours(m, words) for m in ("M1", "M2", "M2s"))
        rows = []
        for w in words:
            rows.append({
                "word": w,
                "cos_cont": float(self.m1[w] @ self.m2[w]),
                "cos_align": float(self.m1[w] @ self.m2s_al[w]),
                "nn10": nn_overlap(n1[w], n2[w]),
                "nn10_M1_M2s": nn_overlap(n1[w], n2s[w]),
                "freq_P1": int(self.counts["P1"].get(w, 0)),
                "freq_P2": int(self.counts["P2"].get(w, 0)),
            })
        return pd.DataFrame(rows).set_index("word")

    # -- 2.5 main table ------------------------------------------------------
    def drift_table(self) -> tuple:
        """Table of all target words sorted by drift (most drifted first), and the
        list of target words that could not be scored (not in a vocabulary)."""
        tw = target_words()
        df = self.measures(tw["word"]).join(tw.set_index("word"))
        missing = [w for w in tw["word"] if w not in df.index]
        # Drift ranking: mean of the three per-measure ranks (rank 1 = most
        # drifted = lowest similarity). No single measure is trusted alone:
        # cos_cont under-states drift of words rare in P2 (few updates),
        # cos_align depends on the anchors, NN@10 is coarse (11 values).
        for m in MEASURES:
            df[f"rank_{m}"] = df[m].rank(method="average")
        df["drift_rank"] = df[[f"rank_{m}" for m in MEASURES]].mean(axis=1)
        df = df.sort_values(["drift_rank", "cos_cont"])
        df.insert(0, "group", df.pop("group"))
        return df, missing

    def background_sample(self, n: int = 5000, min_freq: int = 50) -> pd.DataFrame:
        """The three measures on a random sample of ordinary words (frequency
        >= min_freq in both periods): a reference distribution for the target
        words and a larger sample for the correlations between the measures."""
        pool = [w for w in self.m1.words if w in self.m2s
                and self.counts["P1"].get(w, 0) >= min_freq
                and self.counts["P2"].get(w, 0) >= min_freq]
        rng = np.random.default_rng(RANDOM_STATE)
        sample = list(rng.choice(pool, size=min(n, len(pool)), replace=False))
        df = self.measures(sample)
        df.attrs["pool_size"] = len(pool)
        return df

    # -- why unaligned comparisons are meaningless ---------------------------
    def unaligned_demo(self, words, gn: Space) -> pd.DataFrame:
        """cos of the SAME word across spaces: continued, unaligned, aligned."""
        rows = []
        for w in words:
            rows.append({
                "word": w,
                "cos(M1,M2) [continued]": float(self.m1[w] @ self.m2[w]),
                "cos(M1,M2s) [unaligned]": float(self.m1[w] @ self.m2s[w]),
                "cos(M1,M2s R) [aligned]": float(self.m1[w] @ self.m2s_al[w]),
                "cos(M1,GN) [unaligned]": float(self.m1[w] @ gn[w]) if w in gn else np.nan,
            })
        return pd.DataFrame(rows).set_index("word")

    def unaligned_baseline(self, gn: Space, n_random: int = 20_000) -> pd.DataFrame:
        """Is the unaligned cosine of a word with itself any different from the
        cosine of two unrelated words? Measured on the Procrustes anchors, raw
        and after removing each space's mean vector (a direction shared by all
        words, which can coincide across spaces without carrying meaning)."""
        rng = np.random.default_rng(RANDOM_STATE)
        shared = [w for w in self.m1.words[:N_ANCHORS] if w in self.m2s and w in gn]
        A = np.stack([self.m1[w] for w in shared])
        pairs = {"M2s (unaligned)": np.stack([self.m2s[w] for w in shared]),
                 "M2s R (aligned)": np.stack([self.m2s_al[w] for w in shared]),
                 "GN (unaligned)": np.stack([gn[w] for w in shared])}
        i, j = rng.integers(0, len(shared), n_random), rng.integers(0, len(shared), n_random)
        keep = i != j
        i, j = i[keep], j[keep]

        def centred(X):
            from part2.space import unit
            return unit(X - X.mean(axis=0))

        rows = []
        for name, B in pairs.items():
            ma, mb = A.mean(0), B.mean(0)
            Ac, Bc = centred(A), centred(B)
            rows.append({
                "M1 vs": name, "n words": len(shared),
                "cos of the two mean vectors": float(ma @ mb / np.linalg.norm(ma) / np.linalg.norm(mb)),
                "same word: mean cos": float(np.mean(np.sum(A * B, 1))),
                "random pair: mean cos": float(np.mean(np.sum(A[i] * B[j], 1))),
                "same word, centred": float(np.mean(np.sum(Ac * Bc, 1))),
                "random pair, centred": float(np.mean(np.sum(Ac[i] * Bc[j], 1))),
            })
        return pd.DataFrame(rows).set_index("M1 vs")

    # -- neighbour lists for the report --------------------------------------
    def neighbour_table(self, words, k: int = 8) -> pd.DataFrame:
        n1, n2 = self.neighbours("M1", words, k), self.neighbours("M2", words, k)
        return pd.DataFrame({"M1 (2005-2014) neighbours": {w: ", ".join(n1[w]) for w in words},
                             "M2 (2015-2025) neighbours": {w: ", ".join(n2[w]) for w in words}})


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlations between the drift measures (and with frequency)."""
    cols = MEASURES + ["nn10_M1_M2s"]
    d = df[cols].copy()
    d["log_freq_P1"] = np.log10(df["freq_P1"].clip(lower=1))
    d["log_freq_P2"] = np.log10(df["freq_P2"].clip(lower=1))
    rho = pd.DataFrame(index=cols, columns=d.columns, dtype=float)
    pval = rho.copy()
    for a in cols:
        for b in d.columns:
            r, p = spearmanr(d[a], d[b])
            rho.loc[a, b], pval.loc[a, b] = r, p
    out = rho.round(3).astype(str) + " (p=" + pval.map(lambda p: f"{p:.1g}") + ")"
    return out
