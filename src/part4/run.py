"""
CS533 Assignment 1 - Mohammadshayan Shabani (22601496) - m.shabani@bilkent.edu.tr

Part 4 driver (python src/main.py part4). Writes the tables and figures to
results/part4/ and a TREC file for every run of the 4.2 tables to runs/.
"""
import json

import pandas as pd

from config import (DENSE_MODELS, HYBRID_MODELS, PART4_RESULTS, PERIODS, PHRASE_MODELS,
                    QE_MODELS, TEST_SETS, TREC_RUNS_DIR)
from part4 import analysis, qdep, refcheck, temporal, tuning
from part4.data import add_run, load_test_set
from part3.runs import trec_scores
from part4.significance import randomisation_test
from part4.tables import results_table
from utils import log, save_json, save_table

OUT = PART4_RESULTS
BONUS = " ★"          # marks bonus systems in the tables


def export_trec(d, run: str) -> None:
    out = TREC_RUNS_DIR / d.name
    out.mkdir(parents=True, exist_ok=True)
    r = d.ranking(run)
    order = {q: i for i, q in enumerate(d.queries.qids)}
    r = r.assign(o=r["qid"].astype(str).map(order)).sort_values(["o", "rank"])
    with open(out / f"{run}.run", "w") as f:
        for q, g in r.groupby("o", sort=True):
            for dn, rk, s in zip(g["docno"], g["rank"], trec_scores(g["score"])):
                f.write(f"{g['qid'].iloc[0]} Q0 {dn} {rk} {s:.9g} {run}\n")


def _strip(t: pd.DataFrame) -> pd.DataFrame:
    return t[[c for c in t.columns if not c.startswith("_")]]


# ---------------------------------------------------------------------------
# Bonus: query-dependent fusion weight
# ---------------------------------------------------------------------------
def query_dependent_fusion(data: dict) -> dict:
    from part3.data import load_collection
    from part3.dense import load_word_vectors
    from part3.lexical import BM25Index
    wvs = load_word_vectors(HYBRID_MODELS)
    feats = {}
    for period in PERIODS:
        ts = f"KI{period[-1]}"
        bm25 = BM25Index(load_collection(period).tokens)
        feats[ts] = {m: qdep.features(data[ts], m, bm25, wvs[m]) for m in HYBRID_MODELS}
        del bm25
    d1, d2 = data["KI1"], data["KI2"]
    rows, corr, dist, cv_rows = [], {}, {}, []
    for m in HYBRID_MODELS:
        X1, X2 = feats["KI1"][m], feats["KI2"][m]
        corr[m] = qdep.feature_correlations(d1, m, X1)
        sel_res = qdep.fit_predict_select(d1, d2, m, X1, X2)
        variants = {f"qdep-{m}": {"alpha_P1": sel_res["alpha_P1_nomargin"],         # delta = 0
                                  "alpha_P2": sel_res["alpha_P2_nomargin"]},
                    f"qdep-margin-{m}": sel_res,                                     # CV delta
                    f"qdep-regress-{m}": qdep.fit_predict(d1, d2, m, X1, X2)}       # first attempt
        cv_rows.append({"model": m, "α* (fixed, KI1)": sel_res["alpha_star"],
                        "selected δ": sel_res["delta"],
                        **{f"CV MRR@10, δ={k}": v for k, v in sel_res["cv_mrr"].items()}})
        for run, res in variants.items():
            for d, alphas in ((d1, res["alpha_P1"]), (d2, res["alpha_P2"])):
                add_run(d, run, qdep.assemble_run(d, m, alphas))
                dist[(d.name, run)] = alphas.value_counts().sort_index()
        for d in (d1, d2):
            A = qdep.alpha_matrix(d, m)
            fixed = data["_tuned_hyb"][m]
            f, b = d.scores(fixed, "MRR@10"), d.scores("bm25", "MRR@10")
            for run, label in ((f"qdep-regress-{m}", "1 regress α"), (f"qdep-{m}", "2 select α, δ = 0"),
                               (f"qdep-margin-{m}", f"3 select α, δ = {sel_res['delta']} (CV)")):
                q = d.scores(run, "MRR@10")
                rows.append({"test set": d.name + (" (5-fold cross-fitted)" if d is d1 else " (trained on KI1)"),
                             "model": m, "method": label, "BM25": b.mean(),
                             "fixed α (selected on KI1)": f.mean(), "fixed run": fixed,
                             "query-dependent α": q.mean(),
                             "per-query oracle α (upper bound)": A.max(axis=1).mean(),
                             "p (vs fixed α)": randomisation_test(q, f),
                             "p (vs BM25)": randomisation_test(q, b)})
    dist_t = pd.DataFrame(dist).fillna(0).astype(int)
    dist_t.index = [f"α={a:.1f}" for a in dist_t.index]
    return {"table": pd.DataFrame(rows), "coef": pd.DataFrame(corr), "dist": dist_t,
            "cv": pd.DataFrame(cv_rows).set_index("model")}


# ---------------------------------------------------------------------------
def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    log("Loading runs and per-query metrics ...")
    data = {ts: load_test_set(ts) for ts in TEST_SETS}
    phrase_models = [m for m in PHRASE_MODELS if f"dense-ph-{m}" in data["KI1"].run_names]
    summary["phrase runs available"] = bool(phrase_models)
    for ts, d in data.items():
        summary[f"{ts}: queries"] = len(d.queries.qids)
        summary[f"{ts}: runs evaluated"] = len(d.run_names)

    # ------------------------------------------------------------ 4.1
    log("=== 4.1 Metric check against pytrec_eval ===")
    rows = []
    for ts, d in data.items():
        ours = d.pq.loc["bm25"].reindex(d.queries.qids)
        export_trec(d, "bm25")
        exported = pd.read_csv(TREC_RUNS_DIR / ts / "bm25.run", sep=" ",
                               names=["qid", "iteration", "docno", "rank", "score", "tag"])
        for r in refcheck.compare(exported, d.qrels, ours, d.kind):
            rows.append({"test set": ts, **r})
    save_table(pd.DataFrame(rows).set_index(["test set", "metric (ours)", "trec_eval measure"]),
               OUT, "metric_check")

    # ------------------------------------------------------------ 4.3 tuning
    log("=== 4.3 Tune on P1, test on P2 ===")
    tuned = tuning.tune_all(data, QE_MODELS, HYBRID_MODELS, phrase_models)
    save_table(_strip(tuned).set_index(["query type", "method", "model"]), OUT, "tuning")
    save_table(tuning.grid_table(tuned, "QE"), OUT, "tuning_grid_qe")
    save_table(tuning.grid_table(tuned, "Linear hybrid"), OUT, "tuning_grid_alpha")
    tuning.alpha_plot(tuned, OUT / "alpha_curves.png")

    def sel(kind, method, model):
        t = tuned[(tuned["query type"] == kind) & (tuned["method"] == method) & (tuned["model"] == model)]
        return (t["selected run"].iloc[0], t["selected (on P1)"].iloc[0]) if len(t) else (None, None)

    data["_tuned_hyb"] = {m: sel("ki", "Linear hybrid", m)[0] for m in HYBRID_MODELS}

    # ------------------------------------------------------------ bonus: qdep
    log("=== Bonus: query-dependent fusion weight ===")
    qd = query_dependent_fusion(data)
    save_table(qd["table"].set_index(["test set", "model", "method"]), OUT, "qdep_results")
    save_table(qd["coef"], OUT, "qdep_feature_correlations")
    save_table(qd["cv"], OUT, "qdep_margin_cv")
    save_table(qd["dist"], OUT, "qdep_alpha_distribution")

    # ------------------------------------------------------------ 4.2 main tables
    log("=== 4.2 Main results ===")
    main_runs = {}
    for ts, d in ((k, v) for k, v in data.items() if not k.startswith("_")):
        kind = d.kind
        rows = [("Lexical", "TF-IDF", "tfidf"), ("Lexical", "BM25", "bm25")]
        rows += [("Dense (tf-idf)", f"Dense {m}", f"dense-{m}") for m in DENSE_MODELS]
        rows += [("Dense (SIF)" + BONUS, f"Dense-SIF {m}" + BONUS, f"dense-sif-{m}") for m in DENSE_MODELS]
        for m in QE_MODELS:
            r, s = sel(kind, "QE", m)
            rows.append(("QE", f"QE {m} ({s})" + (BONUS if m == "M2s" else ""), r))
        for m in HYBRID_MODELS:
            r, s = sel(kind, "Linear hybrid", m)
            rows.append(("Linear hybrid", f"Hybrid {m} ({s})" + (BONUS if m == "M2s" else ""), r))
        rows += [("RRF", f"RRF {m}" + (BONUS if m == "M2s" else ""), f"rrf-{m}") for m in HYBRID_MODELS]
        if kind == "ki":
            rows += [("Query-dependent hybrid" + BONUS, f"Hybrid {m}, α(q)" + BONUS, f"qdep-{m}")
                     for m in HYBRID_MODELS]
        if phrase_models:
            rows.append(("Phrases" + BONUS, "BM25 (phrase tokens)" + BONUS, "bm25-ph"))
            rows += [("Phrases" + BONUS, f"Dense {m} (phrases)" + BONUS, f"dense-ph-{m}") for m in phrase_models]
            for m in phrase_models:
                r, s = sel(kind, "QE (phrases)", m)
                rows.append(("Phrases" + BONUS, f"QE {m} (phrases, {s})" + BONUS, r))
        raw, fmt = results_table(d, rows)
        save_table(raw, OUT, f"main_{ts}_raw")
        save_table(fmt, OUT, f"main_{ts}")
        main_runs[ts] = list(raw["run"])
        for r in raw["run"]:
            export_trec(d, r)
    summary["TREC run files"] = {ts: len(v) for ts, v in main_runs.items()}

    # ------------------------------------------------------------ 4.4 temporal
    log("=== 4.4 Temporal generalisation ===")
    systems = {("Dense", m): {ts: f"dense-{m}" for ts in TEST_SETS} for m in DENSE_MODELS}
    systems[("BM25", "–")] = {ts: "bm25" for ts in TEST_SETS}
    for m in QE_MODELS:
        systems[("QE", m)] = {ts: sel(TEST_SETS[ts][1], "QE", m)[0] for ts in TEST_SETS}
    save_table(temporal.generalisation_table(data, systems), OUT, "temporal_table")
    comps = []
    for ts in TEST_SETS:
        comps += [("M2 vs M1 (does continued training lose on P1 / gain on P2?)", ts, "dense-M2", "dense-M1"),
                  ("M2 vs M2s (continued vs from scratch)", ts, "dense-M2", "dense-M2s"),
                  ("M1 vs GN", ts, "dense-M1", "dense-GN"),
                  ("M2 vs GN", ts, "dense-M2", "dense-GN")]
        k = TEST_SETS[ts][1]
        comps += [("QE M2 vs QE M1", ts, sel(k, "QE", "M2")[0], sel(k, "QE", "M1")[0])]
    save_table(temporal.paired_comparisons(data, comps).set_index(["question", "test set"]),
               OUT, "temporal_tests")
    years = {}
    for ts in ("KI2", "KI1"):
        years[ts] = temporal.per_year(data[ts], {"BM25": "bm25", "Dense M1": "dense-M1", "Dense M2": "dense-M2",
                                                "Dense M2s": "dense-M2s", "Dense GN": "dense-GN"})
        save_table(years[ts], OUT, f"per_year_{ts}")
    temporal.per_year_plot(years, OUT / "per_year.png")

    # ------------------------------------------------------------ 4.5 per query
    log("=== 4.5 Per-query analysis ===")
    from part2.space import Space
    from part3.dense import load_word_vectors
    wv = load_word_vectors(["M1", "M2"])
    m1v, m2v = wv["M1"].kv.key_to_index, wv["M2"].kv.key_to_index
    na = analysis.new_word_analysis(data["KI2"], m1v, m2v)
    save_table(na["table"].set_index(["metric", "queries"]), OUT, "a_new_words")
    save_table(na["words"].rename("queries").to_frame().head(25), OUT, "a_new_words_list")
    save_table(na["examples"].sort_values("Δ RR@10 (M2 − M1)"), OUT, "a_new_words_examples")
    summary["4.5a queries with a new word"] = na["n_subset"]

    m1s, m2s = Space.from_kv(wv["M1"].kv), Space.from_kv(wv["M2"].kv)
    top = {"top-10": analysis.top_drifted_words(10), "top-20": analysis.top_drifted_words(20)}
    summary["4.5b top drifted words"] = top
    for ts in ("KI2", "KI1"):
        dr = analysis.drift_analysis(data[ts], m1s, m2s, top)
        save_table(dr["table"].set_index("group"), OUT, f"b_drift_{ts}")
        save_table(dr["examples"], OUT, f"b_drift_examples_{ts}")
        summary[f"4.5b Spearman(query drift, ΔRR M2−M1) {ts}"] = dr["spearman"]

    r1, s1 = sel("topic", "QE", "M1")
    r2, s2 = sel("topic", "QE", "M2")
    m_show = int(s2.split(",")[0].split("=")[1])
    tq = analysis.topic_qe_analysis(data["T-C2"], r1, r2, m_show)
    save_table(tq["table"], OUT, "c_topics_C2")
    summary["4.5c runs"] = {"QE M1": r1, "QE M2": r2, "expansion terms shown": m_show}

    hyb, _ = sel("ki", "Linear hybrid", "M2")
    ex = analysis.hybrid_examples(data["KI2"], hyb, "dense-M2")
    save_table(ex.set_index(["case", "qid"]), OUT, "d_hybrid_examples")
    summary["4.5d hybrid run"] = hyb

    save_json(summary, OUT, "summary")
    log(f"Part 4 done. Results in {OUT}")
    print(json.dumps(summary, indent=2, default=str))
