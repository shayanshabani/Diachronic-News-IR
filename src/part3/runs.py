"""
Part 3 - Top-k selection and run storage.

A *ranking* of one query is a pair (doc_indices, scores), best first. A *run* is
one ranking per query. All runs of a test set are kept in one compact Parquet
file (data/runs/<test set>.parquet: run, qid, doc, rank, score) that Part 4
evaluates; any run can be exported to the TREC format

    qid Q0 docno rank score tag

(top 100 per query) for the submission (runs/<test set>/<run>.run).

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import numpy as np
import pandas as pd

from config import ALL_RUNS_DIR, TOP_K, TREC_RUNS_DIR

EMPTY = (np.empty(0, np.int64), np.empty(0, np.float32))


def top_k(scores: np.ndarray, k: int = TOP_K, positive_only: bool = False) -> tuple:
    """Best k entries of one score vector, sorted by score (desc) and, for ties,
    by document index (asc) so that every ranking is deterministic (ties exactly
    at the cut-off are resolved by argpartition, also deterministically).
    positive_only: keep only scores > 0 (lexical models: a document that
    shares no term with the query is not retrieved)."""
    k = min(k, scores.shape[0])
    idx = np.argpartition(-scores, k - 1)[:k]
    if positive_only:
        idx = idx[scores[idx] > 0]
    order = np.lexsort((idx, -scores[idx]))
    idx = idx[order]
    return idx, scores[idx].astype(np.float32)


def top_k_rows(S: np.ndarray, k: int = TOP_K, positive_only: bool = False) -> list:
    return [top_k(row, k, positive_only) for row in S]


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


def write_trec(qids, rankings, docnos, tag: str, path) -> None:
    with open(path, "w") as f:
        for qid, (idx, sc) in zip(qids, rankings):
            for r, (d, s) in enumerate(zip(idx, sc), start=1):
                f.write(f"{qid} Q0 {docnos[d]} {r} {s:.6f} {tag}\n")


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
