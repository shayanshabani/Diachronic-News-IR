"""
Part 4.1 - Check our metric implementation against pytrec_eval (trec_eval).

Two known differences are handled explicitly:
  * trec_eval re-sorts a run by score (ties broken by docno) and ignores the rank
    column; we pass score = 1000 - rank so that it evaluates exactly our ranking.
  * trec_eval's map_cut.100 divides by R (all relevant documents), Appendix B's
    AP@100 by min(R, 100). We report the raw difference AND the difference after
    rescaling trec_eval's value by R / min(R, 100).
  * MRR@10 = trec_eval recip_rank on the run cut to its top 10.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import pandas as pd
import pytrec_eval


def _run_dict(run: pd.DataFrame, cut: int = 100) -> dict:
    out = {}
    for qid, d, r in zip(run["qid"].astype(str), run["docno"], run["rank"]):
        if r <= cut:
            out.setdefault(qid, {})[d] = float(1000 - r)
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
