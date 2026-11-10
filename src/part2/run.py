"""
CS533 Assignment 1 - Mohammadshayan Shabani (22601496) - m.shabani@bilkent.edu.tr

Part 2 driver (python src/main.py part2). Trains the models if needed and
writes all tables and figures to results/part2/.
"""
import json

import numpy as np
import pandas as pd

from config import (ANALOGY_WORDS, MODEL_DIR, PART2_RESULTS, PLOT_WORDS,
                    PROCRUSTES_FILE, SANITY_WORDS, UNALIGNED_DEMO_WORDS)
from part2 import embeddings as emb
from part2.drift import DriftAnalysis, correlations, fit_procrustes, target_words
from part2.emerging import emerging_words, temporal_analogues
from part2.gn_view import GNView
from part2.space import Space, corpus_counts
from part2.visualise import drift_figure, measures_scatter
from utils import log, save_json, save_table, timer

OUT = PART2_RESULTS


def run(retrain: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}

    # ------------------------------------------------------- 2.1 - 2.4 models
    log("=== 2.1-2.3 Train Word2Vec models (skipped if already trained) ===")
    train_log = emb.train_all(retrain=retrain)
    log("=== 2.4 Google News model ===")
    emb.prepare_gn()
    kv = emb.load_models()
    counts = {p: corpus_counts(p) for p in ("P1", "P2")}

    rows = []
    for name in ("M1", "M2", "M2s"):
        e = train_log[name]
        rows.append({"model": name, "trained on": e["corpus"],
                     "initialised from": "M1" if name == "M2" else "random",
                     "vocab_size": e["vocab_size"],
                     "words_added": e.get("words_added", np.nan),
                     "train_seconds": e["train_seconds"], "workers": e["workers"]})
    rows.append({"model": "GN", "trained on": "Google News (~100B words, 2013)",
                 "initialised from": "-", "vocab_size": len(kv["GN"]),
                 "words_added": np.nan, "train_seconds": np.nan, "workers": np.nan})
    save_table(pd.DataFrame(rows).set_index("model"), OUT, "models")
    summary["machine"] = train_log["M1"]["machine"]
    summary["M2_vocab_before"] = train_log["M2"]["vocab_before"]
    summary["M2_words_added"] = train_log["M2"]["words_added"]
    summary["M2_build_vocab_seconds"] = train_log["M2"]["build_vocab_seconds"]

    # Spaces (unit vectors). M1 / M2s words are in decreasing frequency order.
    m1, m2, m2s = (Space.from_kv(kv[n]) for n in ("M1", "M2", "M2s"))
    stale = [w for w in m1.words if w not in m2s]
    summary["M1_words_seen_lt10_in_P2"] = len(stale)
    summary["M1_words_absent_from_P2"] = int(sum(counts["P2"].get(w, 0) == 0 for w in stale))

    # 2.1 sanity check
    save_table(pd.DataFrame({"M1: 8 nearest neighbours": {
        w: ", ".join(f"{x} ({s:.2f})" for x, s in m1.nearest(m1[w], 8, exclude=[w]))
        for w in SANITY_WORDS if w in m1}}), OUT, "sanity_neighbours_M1")

    # 2.4 lookup rule for GN
    gnv = GNView(kv["GN"], m1, m2, m2s.words)
    tw = target_words()
    save_table(gnv.lookup_table(list(tw["word"]) + ANALOGY_WORDS), OUT, "gn_lookup")
    summary["2.4_gn_candidate_sets"] = gnv.stats
    def _form(w):
        k = emb.gn_key(kv["GN"], w)
        return ("not found" if k is None else "w" if k == w
                else "w.capitalize()" if k == w.capitalize() else "w.upper()")
    summary["2.4_M1_vocab_lookup_forms"] = pd.Series(
        [_form(w) for w in m1.words]).value_counts().to_dict()

    # ------------------------------------------------------- 2.5 drift
    log("=== 2.5 Semantic drift ===")
    R, pstats = fit_procrustes(m1, m2s)
    np.save(MODEL_DIR / PROCRUSTES_FILE, R)
    summary["2.5_procrustes"] = pstats
    da = DriftAnalysis(m1, m2, m2s, R, counts)

    with timer("Drift table"):
        drift, missing = da.drift_table()
    summary["2.5_target_words_not_scored"] = missing
    save_table(drift, OUT, "drift_table")
    with timer("Background sample"):
        bg = da.background_sample()
    summary["2.5_background_pool"] = bg.attrs["pool_size"]
    save_table(bg.describe().T, OUT, "drift_background_stats")
    # percentile of each target word within the background distribution
    pct = pd.DataFrame({m: drift[m].map(lambda v, m=m: (bg[m] < v).mean() * 100)
                        for m in ("cos_cont", "cos_align", "nn10")})
    pct.columns = [f"pctile_{c}" for c in pct.columns]
    save_table(drift[["group"]].join(pct.round(1)), OUT, "drift_percentiles")

    save_table(correlations(drift), OUT, "spearman_targets")
    save_table(correlations(bg), OUT, "spearman_background")

    most = list(drift.index[:5])
    stable = list(drift.index[-2:])
    summary["2.5_most_drifted"], summary["2.5_most_stable"] = most, stable
    save_table(da.neighbour_table(most + stable), OUT, "drift_neighbours")
    save_table(da.unaligned_demo(UNALIGNED_DEMO_WORDS, gnv.gn), OUT, "unaligned_demo")
    save_table(da.unaligned_baseline(gnv.gn), OUT, "unaligned_baseline")
    measures_scatter(drift, bg, OUT / "drift_measures_scatter.png")

    # ------------------------------------------------------- 2.6 GN
    log("=== 2.6 The pretrained model's view ===")
    words = list(drift.index)
    gn_cmp, gn_lists = gnv.compare(words)
    save_table(gn_cmp.join(drift[["group"]]).sort_values("NN@10(M1,M2)"), OUT, "gn_overlap")
    save_table(GNView.summary(gn_cmp, drift["group"]), OUT, "gn_overlap_summary")
    search_spaces = {"GN restricted": "GN", "M1 restricted": "M1", "M2 restricted": "M2",
                     "GN over all resolvable M1 words": "GN (all M1 vocab)"}
    neighbours = {label: {w: ", ".join(neighbours[key]) for w, neighbours in gn_lists.items()}
                  for label, key in search_spaces.items()}
    save_table(pd.DataFrame(neighbours), OUT, "gn_neighbours")
    casing = gnv.casing_table(words)
    save_table(casing, OUT, "gn_casing")
    save_table(GNView.casing_summary(casing, drift["group"]), OUT, "gn_casing_summary")

    # ------------------------------------------------------- 2.7 plots
    log("=== 2.7 Drift plots ===")
    plot_words = PLOT_WORDS or list(drift[drift["group"] == "drift candidate"].index[:4])
    summary["2.7_plot_words"] = plot_words
    nb1, nb2 = da.neighbours("M1", plot_words, 8), da.neighbours("M2", plot_words, 8)
    drift_figure(plot_words, m1, m2, nb1, nb2, OUT / "drift_pca.png")

    # ------------------------------------------------------- 2.8 emerging words
    log("=== 2.8 Emerging words and temporal analogies ===")
    save_table(emerging_words(m1, kv["M2s"], counts), OUT, "emerging_words")
    save_table(temporal_analogues(ANALOGY_WORDS, m1, m2, da.m2s_al, counts),
               OUT, "temporal_analogues")

    save_json(summary, OUT, "summary")
    log(f"Part 2 done. Results in {OUT}")
    print(json.dumps(summary, indent=2, default=str))
