"""
Part 4 - Access to the runs of Part 3 (and of the phrase bonus) and to their
per-query metrics, cached in data/eval/<test set>.parquet (recomputed when a run
file is newer than the cache).

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
from dataclasses import dataclass, field

import pandas as pd

from config import ALL_RUNS_DIR, EVAL_DIR, TEST_SETS
from part3.data import queries_for
from part3.runs import load_runs
from part4.metrics import evaluate, load_qrels


@dataclass
class TestSetData:
    name: str
    kind: str                       # "ki" / "topic"
    period: str
    queries: object                 # part3.data.QuerySet (retrieval tokens etc.)
    qrels: pd.DataFrame
    runs: pd.DataFrame              # run, qid, doc, rank, score, docno
    docnos: list
    pq: pd.DataFrame = field(repr=False, default=None)    # per-query metrics, (run, qid)

    def scores(self, run: str, metric: str) -> pd.Series:
        """Per-query values (indexed by qid, in query order) of one run."""
        return self.pq.loc[run, metric].reindex(self.queries.qids)

    def mean(self, run: str, metric: str) -> float:
        return float(self.scores(run, metric).mean())

    def ranking(self, run: str) -> pd.DataFrame:
        return self.runs[self.runs["run"] == run]

    @property
    def run_names(self):
        return list(self.pq.index.get_level_values("run").unique())


def load_test_set(name: str) -> TestSetData:
    period, kind = TEST_SETS[name]
    runs, docnos = load_runs(name, include_phrases=True)
    qs = queries_for(name)
    qrels = load_qrels(name)
    d = TestSetData(name, kind, period, qs, qrels, runs, docnos)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    cache = EVAL_DIR / f"{name}.parquet"
    sources = [p for p in ALL_RUNS_DIR.glob(f"{name}*.parquet") if "docnos" not in p.name]
    fresh = cache.exists() and all(cache.stat().st_mtime > p.stat().st_mtime for p in sources)
    if fresh:
        d.pq = pd.read_parquet(cache)
    else:
        d.pq = evaluate(runs, qrels, qs.qids, kind)
        d.pq.to_parquet(cache)
    return d


def add_run(d: TestSetData, name: str, rankings: pd.DataFrame) -> None:
    """Register a run built in Part 4 (e.g. the query-dependent hybrid): append
    its rows and its per-query metrics."""
    rankings = rankings.assign(run=name)
    d.runs = pd.concat([d.runs, rankings], ignore_index=True)
    pq = evaluate(rankings, d.qrels, d.queries.qids, d.kind)
    d.pq = pd.concat([d.pq.drop(index=name, level="run", errors="ignore"), pq])
