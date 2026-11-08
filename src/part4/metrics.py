"""
Part 4.1 - Evaluation metrics, implemented from the definitions of Appendix B.

Let rel_i(q) in {0,1} be the relevance of the document at rank i, R_q the number
of relevant documents of q and P@k(q) = (1/k) sum_{i<=k} rel_i(q).

  AP@k(q)  = 1 / min(R_q, k) * sum_{i<=k} P@i(q) rel_i(q)     (NOT / #relevant retrieved)
  MAP@k    = mean of AP@k
  known item (R_q = 1, target at rank r):
  RR@10(q) = 1/r if r <= 10 else 0;  MRR@10 = mean;  Success@k = fraction with r <= k;
  Recall@100 = Success@100.

Every query of the test set is averaged in: a query for which a run retrieves
nothing scores 0 on every metric.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import numpy as np
import pandas as pd

from config import OFFICIAL_TC_DIR, TEST_SETS


def load_qrels(test_set: str) -> pd.DataFrame:
    period, kind = TEST_SETS[test_set]
    f = f"qrels_ki_{period}.txt" if kind == "ki" else f"qrels_topics_{period}.txt"
    q = pd.read_csv(OFFICIAL_TC_DIR / f, sep=" ", header=None, names=["qid", "iter", "docno", "rel"])
    return q[q["rel"] > 0][["qid", "docno"]]


def evaluate(runs: pd.DataFrame, qrels: pd.DataFrame, qids: list, kind: str) -> pd.DataFrame:
    """Per-query metrics of every run in `runs` (columns run, qid, docno, rank).
    Returns a DataFrame indexed by (run, qid) covering ALL qids of the test set."""
    df = runs[["run", "qid", "docno", "rank"]].copy()
    df["qid"] = df["qid"].astype(str)
    rel = set(zip(qrels["qid"], qrels["docno"]))
    df["rel"] = [(q, d) in rel for q, d in zip(df["qid"], df["docno"])]
    full = pd.MultiIndex.from_product([df["run"].astype(str).unique(), qids], names=["run", "qid"])

    if kind == "ki":
        r = df[df["rel"]].groupby(["run", "qid"], observed=True)["rank"].min()
        r.index = r.index.set_levels([r.index.levels[0].astype(str), r.index.levels[1]])
        r = r.reindex(full).fillna(0).astype(int)                 # 0 = not retrieved
        out = pd.DataFrame({
            "MRR@10": np.where((r > 0) & (r <= 10), 1.0 / r.clip(lower=1), 0.0),
            "Success@1": ((r > 0) & (r <= 1)).astype(float),
            "Success@10": ((r > 0) & (r <= 10)).astype(float),
            "Recall@100": ((r > 0) & (r <= 100)).astype(float),
            "rank": r,
        }, index=full)
        return out

    n_rel = qrels.groupby("qid").size()
    df = df.sort_values(["run", "qid", "rank"])
    df["cum_rel"] = df.groupby(["run", "qid"], observed=True)["rel"].cumsum()
    df["prec_at_i"] = df["cum_rel"] / df["rank"]
    g = df.groupby(["run", "qid"], observed=True)
    out = pd.DataFrame({
        "P@10": g.apply(lambda x: x.loc[x["rank"] <= 10, "rel"].sum() / 10, include_groups=False),
        "P@100": g.apply(lambda x: x.loc[x["rank"] <= 100, "rel"].sum() / 100, include_groups=False),
        "sum_prec": g.apply(lambda x: (x["prec_at_i"] * x["rel"])[x["rank"] <= 100].sum(),
                            include_groups=False),
    })
    out.index = out.index.set_levels([out.index.levels[0].astype(str), out.index.levels[1]])
    out = out.reindex(full).fillna(0.0)
    R = out.index.get_level_values("qid").map(n_rel).fillna(0).to_numpy()
    denom = np.minimum(R, 100)
    out["MAP@100"] = np.where(denom > 0, out["sum_prec"] / np.maximum(denom, 1), 0.0)
    out["R"] = R
    return out.drop(columns="sum_prec")
