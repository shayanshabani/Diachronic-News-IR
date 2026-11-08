"""
Part 4.5 - Per-query analysis.

(a) KI2 queries with a word that M1 does not know but M2 does: M1 vs M2 dense.
(b) Link to Part 2: do queries with drifted words behave differently?
(c) Per-topic MAP@100 on C2 for BM25, QE-M1, QE-M2, with the expansion terms.
(d) Known-item queries where the hybrid beats / loses to BM25.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import ALL_RUNS_DIR, CLEAN_PARQUET, OFFICIAL_TC_DIR, PART2_RESULTS
from part4.significance import randomisation_test, unpaired_permutation_test


# ---------------------------------------------------------------------------
# (a) new words
# ---------------------------------------------------------------------------
def new_word_analysis(d, m1_vocab, m2_vocab, run_m1="dense-M1", run_m2="dense-M2") -> dict:
    new = {q: [t for t in toks if t not in m1_vocab and t in m2_vocab]
           for q, toks in zip(d.queries.qids, d.queries.tokens)}
    subset = [q for q, w in new.items() if w]
    rest = [q for q, w in new.items() if not w]
    rows = []
    for m in ("MRR@10", "Recall@100"):
        a, b = d.scores(run_m1, m), d.scores(run_m2, m)
        bm = d.scores("bm25", m)
        for name, qs in (("with a new word", subset), ("without", rest), ("all", list(new))):
            rows.append({"metric": m, "queries": name, "n": len(qs), "BM25": bm[qs].mean(),
                         "Dense M1": a[qs].mean(), "Dense M2": b[qs].mean(),
                         "M2 − M1": b[qs].mean() - a[qs].mean(),
                         "p (M2 vs M1, paired)": randomisation_test(b[qs], a[qs])})
        diff = b - a
        rows.append({"metric": m, "queries": "difference of (M2 − M1) between the two groups",
                     "n": len(subset) + len(rest),
                     "M2 − M1": diff[subset].mean() - diff[rest].mean(),
                     "p (M2 vs M1, paired)": unpaired_permutation_test(diff[subset], diff[rest])})
    words = pd.Series([w for q in subset for w in new[q]]).value_counts()
    rank = lambda run: d.scores(run, "rank")
    ex = pd.DataFrame({"query": dict(zip(d.queries.qids, d.queries.texts)),
                       "new word(s)": {q: ", ".join(w) for q, w in new.items()},
                       "rank M1": rank(run_m1), "rank M2": rank(run_m2), "rank BM25": rank("bm25")}).loc[subset]
    ex["Δ RR@10 (M2 − M1)"] = (d.scores(run_m2, "MRR@10") - d.scores(run_m1, "MRR@10"))[subset]
    return {"table": pd.DataFrame(rows), "n_subset": len(subset), "words": words, "examples": ex}


# ---------------------------------------------------------------------------
# (b) drift
# ---------------------------------------------------------------------------
def drift_analysis(d, m1_space, m2_space, top_drifted: list, run_m1="dense-M1",
                   run_m2="dense-M2") -> dict:
    """Per query: the largest drift (1 - cos_cont) among its words known to both
    models; groups by (i) containing one of Part 2's most drifted words and
    (ii) quartiles of that query drift."""
    drift = {}
    for q, toks in zip(d.queries.qids, d.queries.tokens):
        cs = [float(m1_space[t] @ m2_space[t]) for t in toks if t in m1_space and t in m2_space]
        drift[q] = 1 - min(cs) if cs else np.nan
    drift = pd.Series(drift)
    delta = d.scores(run_m2, "MRR@10") - d.scores(run_m1, "MRR@10")
    bm = d.scores("bm25", "MRR@10")
    has_top = pd.Series({q: any(t in top_drifted for t in toks)
                         for q, toks in zip(d.queries.qids, d.queries.tokens)})
    rows = []
    for name, mask in (("contains a top-drifted word (Part 2)", has_top),
                       ("all other queries", ~has_top)):
        qs = mask[mask].index
        rows.append({"group": name, "n": len(qs), "BM25 MRR@10": bm[qs].mean(),
                     "Dense M1": d.scores(run_m1, "MRR@10")[qs].mean(),
                     "Dense M2": d.scores(run_m2, "MRR@10")[qs].mean(),
                     "M2 − M1": delta[qs].mean(),
                     "p (paired)": randomisation_test(d.scores(run_m2, "MRR@10")[qs],
                                                      d.scores(run_m1, "MRR@10")[qs]) if len(qs) else np.nan})
    valid = drift.dropna()
    quart = pd.qcut(valid, 4, labels=["Q1 (least drift)", "Q2", "Q3", "Q4 (most drift)"])
    for qn in quart.cat.categories:
        qs = quart[quart == qn].index
        rows.append({"group": f"query drift {qn} ({valid[qs].min():.2f}–{valid[qs].max():.2f})",
                     "n": len(qs), "BM25 MRR@10": bm[qs].mean(),
                     "Dense M1": d.scores(run_m1, "MRR@10")[qs].mean(),
                     "Dense M2": d.scores(run_m2, "MRR@10")[qs].mean(),
                     "M2 − M1": delta[qs].mean(),
                     "p (paired)": randomisation_test(d.scores(run_m2, "MRR@10")[qs],
                                                      d.scores(run_m1, "MRR@10")[qs])})
    rho, p = spearmanr(valid, delta[valid.index])
    hits = pd.DataFrame({"query": dict(zip(d.queries.qids, d.queries.texts)),
                         "drifted word(s)": {q: ", ".join(t for t in toks if t in top_drifted)
                                             for q, toks in zip(d.queries.qids, d.queries.tokens)},
                         "rank M1": d.scores(run_m1, "rank"), "rank M2": d.scores(run_m2, "rank"),
                         "rank BM25": d.scores("bm25", "rank")})[has_top]
    return {"table": pd.DataFrame(rows), "spearman": (float(rho), float(p)), "examples": hits}


# ---------------------------------------------------------------------------
# (c) per-topic QE analysis
# ---------------------------------------------------------------------------
def topic_qe_analysis(d, run_m1: str, run_m2: str, m: int) -> dict:
    t = pd.DataFrame({"topic": dict(zip(d.queries.qids, d.queries.texts)),
                      "BM25": d.scores("bm25", "MAP@100"),
                      "QE M1": d.scores(run_m1, "MAP@100"),
                      "QE M2": d.scores(run_m2, "MAP@100")})
    t["QE M2 − BM25"] = t["QE M2"] - t["BM25"]
    t["QE M2 − QE M1"] = t["QE M2"] - t["QE M1"]
    exp = pd.read_parquet(ALL_RUNS_DIR / "expansions.parquet")
    exp = exp[(exp["test set"] == d.name) & (exp["rank"] <= m)]
    terms = exp.groupby(["qid", "model"])["term"].apply(", ".join).unstack()
    t["expansion M1"] = terms["M1"]
    t["expansion M2"] = terms["M2"]
    return {"table": t.sort_values("QE M2 − BM25", ascending=False)}


# ---------------------------------------------------------------------------
# (d) hybrid vs BM25 examples
# ---------------------------------------------------------------------------
def doc_texts(period: str, docnos: list) -> dict:
    coll = pd.read_csv(OFFICIAL_TC_DIR / f"collection_{period}.tsv", sep="\t")
    coll = coll[coll["docno"].isin(set(docnos))]
    clean = pd.read_parquet(CLEAN_PARQUET, columns=["web_url", "text"])
    m = coll.merge(clean, on="web_url")
    return dict(zip(m["docno"], m["text"]))


def hybrid_examples(d, run_hyb: str, run_dense: str, n: int = 3) -> pd.DataFrame:
    rr_h, rr_b = d.scores(run_hyb, "MRR@10"), d.scores("bm25", "MRR@10")
    rk = {r: d.scores(r, "rank") for r in ("bm25", run_hyb, run_dense)}
    diff = (rr_h - rr_b)
    wins = diff[diff > 0].sort_values(ascending=False).index[:n]
    losses = diff[diff < 0].sort_values().index[:n]
    targets = dict(zip(d.queries.qids, d.queries.targets))
    toks = dict(zip(d.queries.qids, d.queries.tokens))
    # the document BM25 / the hybrid put first
    top1 = {}
    for r in ("bm25", run_hyb):
        x = d.ranking(r)
        top1[r] = dict(zip(x[x["rank"] == 1]["qid"].astype(str), x[x["rank"] == 1]["docno"]))
    need = [targets[q] for q in list(wins) + list(losses)] + \
           [top1[r].get(q) for r in top1 for q in list(wins) + list(losses)]
    texts = doc_texts(d.period, [x for x in need if x])
    from part3.data import retrieval_tokens
    rows = []
    for kind, qs in (("hybrid wins", wins), ("hybrid loses", losses)):
        for q in qs:
            tt = set(retrieval_tokens(texts[targets[q]]))
            rows.append({
                "case": kind, "qid": q, "query": dict(zip(d.queries.qids, d.queries.texts))[q],
                "rank BM25": rk["bm25"][q], "rank hybrid": rk[run_hyb][q], "rank dense": rk[run_dense][q],
                "query terms in target": f"{sum(t in tt for t in toks[q])}/{len(toks[q])}",
                "target text": texts[targets[q]][:220],
                "top-1 of the losing system": (texts.get(top1[run_hyb if kind == 'hybrid loses' else 'bm25'].get(q), "")[:160]),
            })
    return pd.DataFrame(rows)


def top_drifted_words(k: int = 10) -> list:
    t = pd.read_csv(PART2_RESULTS / "drift_table.csv", index_col=0)
    return list(t.index[:k])
