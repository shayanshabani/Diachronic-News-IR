"""
CS533 Assignment 1 - Mohammadshayan Shabani (22601496) - m.shabani@bilkent.edu.tr

Part 3: top-k selection and storing runs. All runs of a test set go into one
parquet file (used by Part 4), and selected runs are written in TREC format.
"""
import numpy as np
import pandas as pd

from config import ALL_RUNS_DIR, TOP_K, TREC_RUNS_DIR

EMPTY = (np.empty(0, np.int64), np.empty(0, np.float32))


def top_k(scores: np.ndarray, k: int = TOP_K) -> tuple:
    """Sort by score, breaking ties (including at the cutoff) by document index."""
    k = min(k, len(scores))
    if k == 0:
        return EMPTY
    cutoff = np.partition(scores, len(scores) - k)[-k]
    above = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)[:k - len(above)]
    idx = np.concatenate((above, tied))
    idx = idx[np.lexsort((idx, -scores[idx]))]
    return idx, scores[idx].astype(np.float32)


def top_k_rows(S: np.ndarray, k: int = TOP_K) -> list:
    return [top_k(row, k) for row in S]


class RunStore:
    """All runs of one test set."""

    def __init__(self, test_set: str, qids: list, docnos: list):
        self.test_set, self.qids, self.docnos = test_set, list(qids), docnos
        self.runs = {}                       # run name -> list of rankings

    def add(self, name: str, rankings: list) -> None:
        assert len(rankings) == len(self.qids), name
        self.runs[name] = rankings

    def frame(self) -> pd.DataFrame:
        parts = []
        for name, rankings in self.runs.items():
            lens = [len(r[0]) for r in rankings]
            parts.append(pd.DataFrame({
                "run": name,
                "qid": np.repeat(self.qids, lens),
                "doc": np.concatenate([r[0] for r in rankings]).astype(np.int32),
                "rank": np.concatenate([np.arange(1, n + 1) for n in lens]).astype(np.int16),
                "score": np.concatenate([r[1] for r in rankings]).astype(np.float32),
            }))
        df = pd.concat(parts, ignore_index=True)
        df["run"] = df["run"].astype("category")
        df["qid"] = df["qid"].astype("category")
        return df

    def save(self, suffix: str = "") -> None:
        """suffix: "" for Part 3, "_phrases" for the phrase bonus runs (same docnos)."""
        ALL_RUNS_DIR.mkdir(parents=True, exist_ok=True)
        self.frame().to_parquet(ALL_RUNS_DIR / f"{self.test_set}{suffix}.parquet", index=False)
        pd.Series(self.docnos, name="docno").to_frame().to_parquet(
            ALL_RUNS_DIR / f"{self.test_set}_docnos.parquet", index=False)

    def export_trec(self, names) -> None:
        out = TREC_RUNS_DIR / self.test_set
        out.mkdir(parents=True, exist_ok=True)
        for name in names:
            write_trec(self.qids, self.runs[name], self.docnos, name, out / f"{name}.run")


def trec_scores(scores) -> list:
    """Scores for a TREC file, in ranking order. These are the real retrieval
    scores (float32, as stored), except that exactly tied scores are lowered by a
    tiny step (about 1e-6 of the score). trec_eval sorts by score and breaks ties
    by docno, and pytrec_eval compares scores in single precision, so without
    the step it would evaluate a different order than mine (ties are common in
    BM25 and in the zero-score padding)."""
    out, prev = [], None
    for s in np.asarray(scores, dtype=np.float32):
        if prev is not None and s >= prev:
            s = np.float32(prev - max(abs(float(prev)) * 2.0 ** -20, 1e-6))
            while s >= prev:                       # make sure float32 keeps it below
                s = np.nextafter(s, np.float32(-np.inf))
        out.append(s)
        prev = s
    return out


def write_trec(qids, rankings, docnos, tag: str, path) -> None:
    with open(path, "w") as f:
        for qid, (idx, sc) in zip(qids, rankings):
            for r, (d, s) in enumerate(zip(idx, trec_scores(sc)), start=1):
                f.write(f"{qid} Q0 {docnos[d]} {r} {s:.9g} {tag}\n")


def load_runs(test_set: str, include_phrases: bool = False) -> tuple:
    """(runs DataFrame with a docno column, docno list) for Part 4; optionally
    with the phrase bonus runs appended (if they have been produced)."""
    df = pd.read_parquet(ALL_RUNS_DIR / f"{test_set}.parquet")
    ph = ALL_RUNS_DIR / f"{test_set}_phrases.parquet"
    if include_phrases and ph.exists():
        df = pd.concat([df, pd.read_parquet(ph)], ignore_index=True)
        df["run"] = df["run"].astype("category")
        df["qid"] = df["qid"].astype("category")
    docnos = pd.read_parquet(ALL_RUNS_DIR / f"{test_set}_docnos.parquet")["docno"].tolist()
    df["docno"] = np.asarray(docnos)[df["doc"].to_numpy()]
    return df, docnos
