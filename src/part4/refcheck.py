"""
CS533 Assignment 1 - Mohammadshayan Shabani (22601496) - m.shabani@bilkent.edu.tr

Part 4.1: compare our metrics with pytrec_eval on the BM25 runs.
Read the score column from the exported ranking. The reference map_cut
divides by R instead of min(R, 100), so we also compare after rescaling.
"""
import pandas as pd
import pytrec_eval


def _run_dict(run: pd.DataFrame, cut: int = 100) -> dict:
    out = {}
    for qid, d, r, score in run[["qid", "docno", "rank", "score"]].itertuples(index=False, name=None):
        if r <= cut:
            out.setdefault(qid, {})[d] = float(score)
    return out


def compare(run: pd.DataFrame, qrels: pd.DataFrame, ours: pd.DataFrame, kind: str) -> list:
    """run: one run (qid, docno, rank); ours: our per-query metrics of that run
    (indexed by qid). Returns rows {metric, queries, max_abs_diff}."""
    qd = {}
    for q, d in zip(qrels["qid"], qrels["docno"]):
        qd.setdefault(q, {})[d] = 1
    full = _run_dict(run)

    def ev(measures, run_dict):
        res = pytrec_eval.RelevanceEvaluator(qd, measures).evaluate(run_dict)
        return pd.DataFrame(res).T.reindex(ours.index).fillna(0.0)   # missing query = 0

    rows = []
    if kind == "ki":
        ref = ev({"success.1,10", "recall.100"}, full)
        ref["MRR@10"] = ev({"recip_rank"}, _run_dict(run, 10))["recip_rank"]
        pairs = [("MRR@10", "MRR@10"), ("Success@1", "success_1"),
                 ("Success@10", "success_10"), ("Recall@100", "recall_100")]
    else:
        ref = ev({"P.10,100", "map_cut.100"}, full)
        R = ours["R"]
        ref["AP@100 (rescaled)"] = ref["map_cut_100"] * R / R.clip(upper=100)
        pairs = [("P@10", "P_10"), ("P@100", "P_100"), ("MAP@100", "map_cut_100"),
                 ("MAP@100", "AP@100 (rescaled)")]
    for mine, theirs in pairs:
        rows.append({"metric (ours)": mine, "trec_eval measure": theirs, "queries": len(ours),
                     "max |diff| per query": float((ours[mine] - ref[theirs]).abs().max())})
    return rows
