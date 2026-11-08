"""
Driver for Part 3 - Retrieval models.

    python src/main.py part3

For each collection C_k: build the BM25 and TF-IDF indexes and, per embedding
model, the dense document matrix (tf-idf and SIF weighting) and the QE
candidate matrix; run every model on every test set of that collection:

    tfidf, bm25                                   3.1
    dense-<M>, dense-sif-<M>     M in M1 M2 M2s GN 3.2
    qe-<M>-m<m>-l<lambda>        M in M1 M2 GN M2s 3.3 (m in 5/10/20, lambda in 0.5/1.0)
    hyb-<M>-a<alpha>, rrf-<M>    M in M1 M2 GN M2s 3.4 (alpha in 0, 0.1, ..., 1)

All runs (top 100 per query) go to data/runs/<test set>.parquet for Part 4; the
untuned runs are also exported in TREC format to runs/<test set>/. Tables
(OOV, expansions, efficiency, checks) go to results/part3/.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import gc
import json
import time

import numpy as np
import pandas as pd

from config import (ALL_RUNS_DIR, DENSE_MODELS, HYBRID_ALPHAS, HYBRID_MODELS,
                    LATENCY_SAMPLE, PART3_RESULTS, PERIODS, QE_LAMBDA, QE_M, QE_MODELS,
                    QE_SHOW_TOPICS, QUERY_BATCH, RANDOM_STATE)
from part3 import checks
from part3.data import (load_collection, load_known_item_queries, load_topic_queries,
                        queries_for, retrieval_tokens, test_sets_of)
from part3.dense import DenseIndex, load_word_vectors, oov_stats
from part3.hybrid import fuse
from part3.lexical import BM25Index, TfidfIndex
from part3.qe import Expander, expanded_weights
from part3.runs import EMPTY, RunStore, top_k, top_k_rows
from utils import log, save_json, save_table

OUT = PART3_RESULTS


def _batches(n):
    return [slice(s, min(s + QUERY_BATCH, n)) for s in range(0, n, QUERY_BATCH)]


class Clock:
    """Accumulates wall time per (test set, method) for the throughput table."""

    def __init__(self):
        self.rows = []

    def add(self, test_set, method, seconds, n_queries, n_runs=1):
        self.rows.append({"test set": test_set, "method": method, "runs": n_runs,
                          "queries": n_queries, "total_s": seconds,
                          "ms per query per run": 1000 * seconds / n_queries / n_runs})


# ---------------------------------------------------------------------------
# Per-family run producers
# ---------------------------------------------------------------------------
def lexical_runs(store, qs, bm25, tfidf, clock):
    t0 = time.perf_counter()
    rankings = []
    for b in _batches(len(qs.qids)):
        Sb = bm25.scores([bm25.plain_weights(t) for t in qs.tokens[b]])
        rankings += top_k_rows(Sb, positive_only=True)
    store.add("bm25", rankings)
    clock.add(store.test_set, "BM25", time.perf_counter() - t0, len(qs.qids))

    t0 = time.perf_counter()
    rankings = []
    for b in _batches(len(qs.qids)):
        rankings += top_k_rows(tfidf.scores(qs.tokens[b]), positive_only=True)
    store.add("tfidf", rankings)
    clock.add(store.test_set, "TF-IDF", time.perf_counter() - t0, len(qs.qids))


def dense_and_hybrid_runs(store, qs, dense, bm25, model, with_hybrid, clock):
    tag = "dense" if dense.weighting == "tfidf" else "dense-sif"
    t0 = time.perf_counter()
    Q, has = dense.encode_queries(qs.tokens)
    dense_rank, cand_sizes, endpoints_ok = [], [], 0
    hyb = {a: [] for a in HYBRID_ALPHAS}
    rrf = []
    t_hyb = 0.0
    for b in _batches(len(qs.qids)):
        Sd = dense.scores(Q[b])
        Sd[~has[b]] = 0.0                                   # no embedding: s_emb = 0
        tops = [top_k(row) if h else EMPTY for row, h in zip(Sd, has[b])]
        dense_rank += tops
        if with_hybrid:
            th = time.perf_counter()
            Sb = bm25.scores([bm25.plain_weights(t) for t in qs.tokens[b]])
            for r in range(Sd.shape[0]):
                b_top = top_k(Sb[r], positive_only=True)
                lin, rr, nc = fuse(Sb[r], Sd[r], b_top, tops[r], HYBRID_ALPHAS)
                # endpoint check: alpha = 0 reproduces the dense ranking and
                # alpha = 1 the BM25 ranking, i.e. the same score sequences
                # (tied documents may be ordered differently: the fusion breaks
                # ties by the other ranker's score, the single runs by doc index)
                a1 = lin[1.0][0][:len(b_top[0])]
                ok0 = not has[b][r] or np.allclose(Sd[r][lin[0.0][0]], tops[r][1], rtol=0, atol=1e-5)
                endpoints_ok += ok0 and np.allclose(Sb[r][a1], b_top[1], rtol=0, atol=1e-4)
                for a in HYBRID_ALPHAS:
                    hyb[a].append(lin[a])
                rrf.append(rr)
                cand_sizes.append(nc)
            t_hyb += time.perf_counter() - th
    t_dense = time.perf_counter() - t0 - t_hyb
    store.add(f"{tag}-{model}", dense_rank)
    clock.add(store.test_set, f"Dense ({dense.weighting})", t_dense, len(qs.qids))
    if with_hybrid:
        for a in HYBRID_ALPHAS:
            store.add(f"hyb-{model}-a{a:.1f}", hyb[a])
        store.add(f"rrf-{model}", rrf)
        # the hybrid also needs the dense scores: charge them to it as well
        clock.add(store.test_set, "Hybrid (11 linear + RRF)", t_hyb + t_dense, len(qs.qids))
        return {"test set": store.test_set, "model": model,
                "mean |candidates|": float(np.mean(cand_sizes)),
                "min": int(np.min(cand_sizes)), "max": int(np.max(cand_sizes)),
                "queries without embedding": int((~has).sum()),
                "endpoint check passed": f"{endpoints_ok}/{len(qs.qids)}"}
    return None


def qe_runs(store, qs, expander, bm25, model, clock):
    t0 = time.perf_counter()
    exps = expander.expand(qs.tokens)
    t_exp = time.perf_counter() - t0
    t0 = time.perf_counter()
    for m in QE_M:
        for lam in QE_LAMBDA:
            rankings = []
            for b in _batches(len(qs.qids)):
                W = [expanded_weights(t, e, m, lam) for t, e in zip(qs.tokens[b], exps[b])]
                rankings += top_k_rows(bm25.scores(W), positive_only=True)
            store.add(f"qe-{model}-m{m}-l{lam}", rankings)
    n_settings = len(QE_M) * len(QE_LAMBDA)
    clock.add(store.test_set, "QE (expansion + weighted BM25)",
              t_exp + (time.perf_counter() - t0) / n_settings, len(qs.qids))
    return exps


def known_item_sanity(store, qs) -> list:
    """Sanity check only (the evaluation is Part 4): fraction of known-item
    queries whose target is retrieved in the top 100 by each untuned run."""
    doc_of = {d: i for i, d in enumerate(store.docnos)}
    tgt = [doc_of[d] for d in qs.targets]
    return [{"test set": store.test_set, "run": name,
             "target in top 100": float(np.mean([t in set(r[0]) for t, r in zip(tgt, store.runs[name])])),
             "queries with < 100 results": int(sum(len(r[0]) < 100 for r in store.runs[name]))}
            for name in store.runs if not name.startswith(("qe-", "hyb-"))]


# ---------------------------------------------------------------------------
# 3.5 single-query latency
# ---------------------------------------------------------------------------
def measure_latency(texts, bm25, dense, expander) -> pd.DataFrame:
    """Each query processed alone, from raw text to its top-100 ranking."""
    def t_bm25(x):
        toks = retrieval_tokens(x)
        return top_k(bm25.scores([bm25.plain_weights(toks)])[0], positive_only=True)

    def t_dense(x):
        Q, h = dense.encode_queries([retrieval_tokens(x)])
        return top_k(dense.scores(Q)[0]) if h[0] else EMPTY

    def t_qe(x):
        toks = retrieval_tokens(x)
        e = expander.expand([toks], m=10)[0]
        return top_k(bm25.scores([expanded_weights(toks, e, 10, 0.5)])[0], positive_only=True)

    def t_hybrid(x):
        toks = retrieval_tokens(x)
        sb = bm25.scores([bm25.plain_weights(toks)])[0]
        Q, h = dense.encode_queries([toks])
        sd = dense.scores(Q)[0] if h[0] else np.zeros(bm25.N, np.float32)
        lin, _, _ = fuse(sb, sd, top_k(sb, positive_only=True), top_k(sd) if h[0] else EMPTY, [0.5])
        return lin[0.5]

    rows = []
    for name, f in [("BM25", t_bm25), (f"Dense ({dense.wv.name}, tf-idf)", t_dense),
                    (f"QE ({expander.wv.name}, m=10, lambda=0.5)", t_qe),
                    (f"Hybrid linear ({dense.wv.name}, alpha=0.5)", t_hybrid)]:
        f(texts[0])                                         # warm-up
        ts = []
        for x in texts:
            t0 = time.perf_counter()
            f(x)
            ts.append(1000 * (time.perf_counter() - t0))
        rows.append({"method": name, "queries": len(ts), "mean ms": np.mean(ts),
                     "median ms": np.median(ts), "p95 ms": np.percentile(ts, 95)})
    return pd.DataFrame(rows).set_index("method")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ALL_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    summary, clock = {}, Clock()
    index_rows, check_rows, cand_rows, exp_rows, sanity_rows = [], [], [], [], []

    log("Loading word vectors (M1, M2, M2s, GN) ...")
    wvs = load_word_vectors(DENSE_MODELS)

    # ---------------------------------------------------- 3.2 OOV statistics
    oov = []
    for qs in (load_known_item_queries("P1"), load_known_item_queries("P2"), load_topic_queries()):
        for name, wv in wvs.items():
            oov.append({"queries": qs.name, "model": name, **oov_stats(wv, qs.tokens)})
    save_table(pd.DataFrame(oov).set_index(["queries", "model"]), OUT, "oov")

    for period in PERIODS:
        k = period[-1]
        log(f"=== Collection C{k} ===")
        t0 = time.perf_counter()
        coll = load_collection(period)
        t_tok = time.perf_counter() - t0
        t0 = time.perf_counter()
        bm25 = BM25Index(coll.tokens)
        t_bm25 = time.perf_counter() - t0
        t0 = time.perf_counter()
        tfidf = TfidfIndex(coll.tokens)
        t_tfidf = time.perf_counter() - t0
        index_rows += [
            {"collection": coll.name, "index": "load text + tokenise (shared)", "seconds": t_tok, "memory_MB": np.nan},
            {"collection": coll.name, "index": "BM25 (sparse |V| x N)", "seconds": t_bm25, "memory_MB": bm25.memory_MB()},
            {"collection": coll.name, "index": "TF-IDF (sparse |V| x N)", "seconds": t_tfidf, "memory_MB": tfidf.memory_MB()},
        ]
        summary[f"C{k}"] = {"documents": bm25.N, "vocabulary": len(bm25.vocab),
                            "avg_doc_len": bm25.avgdl,
                            "empty_docs": int((bm25.doc_len == 0).sum())}
        log(f"C{k}: {bm25.N:,} docs, |V| = {len(bm25.vocab):,}, avgdl = {bm25.avgdl:.1f}")

        sets = {name: queries_for(name) for name in test_sets_of(period)}
        stores = {name: RunStore(name, qs.qids, coll.docnos) for name, qs in sets.items()}
        for name, qs in sets.items():
            lexical_runs(stores[name], qs, bm25, tfidf, clock)
            check_rows.append({"collection": coll.name, "queries": name,
                               **checks.check_bm25(bm25, coll.tokens, qs.tokens)})

        for model in DENSE_MODELS:
            wv = wvs[model]
            expander = None
            if model in QE_MODELS:
                t0 = time.perf_counter()
                expander = Expander(wv, bm25)
                index_rows.append({"collection": coll.name, "index": f"QE candidates ({model})",
                                   "seconds": time.perf_counter() - t0,
                                   "memory_MB": expander.C.nbytes / 2**20})
                for name, qs in sets.items():
                    exps = qe_runs(stores[name], qs, expander, bm25, model, clock)
                    check_rows.append({"collection": coll.name, "queries": name,
                                       **checks.check_expansions(exps, qs.tokens, bm25)})
                    for qid, e in zip(qs.qids, exps):
                        exp_rows += [{"test set": name, "model": model, "qid": qid, "rank": r + 1,
                                      "term": t, "cos": c} for r, (t, c) in enumerate(e)]
            for weighting in ("tfidf", "sif"):
                t0 = time.perf_counter()
                dense = DenseIndex(wv, bm25, weighting)
                index_rows.append({"collection": coll.name, "index": f"Dense {model} ({weighting})",
                                   "seconds": time.perf_counter() - t0, "memory_MB": dense.memory_MB(),
                                   "collection terms known": dense.n_terms_known,
                                   "docs without embedding": dense.no_embedding_docs})
                check_rows.append({"collection": coll.name, "queries": "-",
                                   **checks.check_dense(dense, coll.tokens)})
                with_hybrid = weighting == "tfidf" and model in HYBRID_MODELS
                for name, qs in sets.items():
                    info = dense_and_hybrid_runs(stores[name], qs, dense, bm25, model,
                                                 with_hybrid, clock)
                    if info:
                        cand_rows.append(info)
                if period == "P2" and model == "M2" and weighting == "tfidf":
                    log("Measuring single-query latency ...")
                    rng = np.random.default_rng(RANDOM_STATE)
                    ki = sets["KI2"]
                    sample = [ki.texts[i] for i in rng.choice(len(ki.texts), LATENCY_SAMPLE, replace=False)]
                    save_table(measure_latency(sample, bm25, dense, expander), OUT, "latency")
                del dense
                gc.collect()
            log(f"C{k}: {model} done")

        for name, store in stores.items():
            if sets[name].targets:
                sanity_rows += known_item_sanity(store, sets[name])
            store.save()
            base = ["tfidf", "bm25"] + [f"dense-{m}" for m in DENSE_MODELS] + \
                   [f"dense-sif-{m}" for m in DENSE_MODELS] + [f"rrf-{m}" for m in HYBRID_MODELS]
            store.export_trec(base)
            summary[f"runs_{name}"] = len(store.runs)
        del bm25, tfidf, coll, stores
        gc.collect()

    # ---------------------------------------------------- tables
    save_table(pd.DataFrame(index_rows).set_index(["collection", "index"]), OUT, "indexing")
    thr = pd.DataFrame(clock.rows).groupby(["test set", "method"], sort=False).agg(
        {"runs": "sum", "queries": "first", "total_s": "sum"})
    thr["ms per query per run"] = 1000 * thr["total_s"] / thr["queries"] / thr["runs"]
    save_table(thr, OUT, "throughput")
    save_table(pd.DataFrame(check_rows).set_index(["collection", "queries", "check"]), OUT, "checks")
    save_table(pd.DataFrame(cand_rows).set_index(["test set", "model"]), OUT, "hybrid_candidates")
    save_table(pd.DataFrame(sanity_rows).pivot(index="run", columns="test set",
                                               values="target in top 100"), OUT, "sanity_known_item_top100")

    exp = pd.DataFrame(exp_rows)
    exp.to_parquet(ALL_RUNS_DIR / "expansions.parquet", index=False)
    show = exp[(exp["qid"].isin(QE_SHOW_TOPICS)) & (exp["rank"] <= 10)]
    topics = load_topic_queries()
    tname = dict(zip(topics.qids, topics.texts))
    for ts in ("T-C1", "T-C2"):
        t = show[show["test set"] == ts].groupby(["qid", "model"])["term"].apply(", ".join).unstack()
        t = t[[m for m in QE_MODELS if m in t.columns]]
        t.index = [f"{q} {tname[q]}" for q in t.index]
        save_table(t, OUT, f"expansion_terms_{ts}")

    save_json(summary, OUT, "summary")
    log(f"Part 3 done. Runs in {ALL_RUNS_DIR}, tables in {OUT}")
    print(json.dumps(summary, indent=2, default=str))
