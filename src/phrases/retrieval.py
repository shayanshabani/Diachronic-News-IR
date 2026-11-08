"""
Bonus - Retrieval with phrase tokens.

The phrased retrieval token stream is  tokenize(text) -> phraser -> stop-word
removal  (the phraser needs the stop words: "secretary of state"); a phrase
token such as middle_east or new_york is kept like any other token. It is
applied to documents AND queries, and a separate BM25 index is built on it.

Runs (top 100, written to data/runs/<test set>_phrases.parquet):
  bm25-ph                       BM25 on phrased tokens (reference for the two below)
  dense-ph-<M>                  dense retrieval (tf-idf weighting), M in M1p, M2p, GN
  qe-ph-<M>-m<m>-l<lambda>      embedding QE + weighted BM25 on the phrased index

GN contains phrases natively (New_York, Secretary_of_State); a phrase token is
looked up as w, then with its non-connector parts capitalised, then upper-case;
single words use the lookup rule of Part 2.4.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import time

import pandas as pd
from gensim.models import Word2Vec
from gensim.models.phrases import ENGLISH_CONNECTOR_WORDS

from config import (CLEAN_PARQUET, GN_FILE, M1P_FILE, M2P_FILE, MODEL_DIR,
                    OFFICIAL_TC_DIR, PERIODS, QE_LAMBDA, QE_M, QUERY_BATCH)
from part2.embeddings import gn_key
from part3.data import QuerySet
from part3.dense import DenseIndex, WordVectors
from part3.lexical import BM25Index
from part3.qe import Expander, expanded_weights
from part3.runs import EMPTY, RunStore, top_k, top_k_rows
from phrases.train import load_phraser, parallel_phrase
from preprocessing import remove_stopwords, tokenize
from utils import log, parallel_map


def gn_phrase_key(kv, word: str):
    if "_" not in word:
        return gn_key(kv, word)
    parts = word.split("_")
    title = "_".join(p if p in ENGLISH_CONNECTOR_WORDS else p.capitalize() for p in parts)
    for cand in (word, title, "_".join(p.capitalize() for p in parts), word.upper()):
        if cand in kv.key_to_index:
            return cand
    return None


def _phrase_and_filter(tokens):
    from phrases.train import phrase_tokens
    return remove_stopwords(phrase_tokens(tokens))


def phrased_collection(period: str) -> tuple:
    coll = pd.read_csv(OFFICIAL_TC_DIR / f"collection_{period}.tsv", sep="\t")
    clean = pd.read_parquet(CLEAN_PARQUET, columns=["web_url", "text"])
    df = coll.merge(clean, on="web_url", how="left", validate="one_to_one")
    toks = parallel_map(tokenize, df["text"].tolist())
    return df["docno"].tolist(), parallel_phrase(toks, _phrase_and_filter)


def phrased_queries(phraser) -> dict:
    def ph(text):
        return remove_stopwords(phraser[tokenize(text)])
    out = {}
    for p in PERIODS:
        q = pd.read_csv(OFFICIAL_TC_DIR / f"queries_ki_{p}.tsv", sep="\t")
        out[f"KI{p[-1]}"] = QuerySet(f"KI{p[-1]}", q["qid"].tolist(), q["query"].tolist(),
                                     [ph(t) for t in q["query"]], q["year"].tolist(), q["docno"].tolist())
    t = pd.read_csv(OFFICIAL_TC_DIR / "topics.tsv", sep="\t")
    out["T"] = QuerySet("T", t["tid"].tolist(), t["query"].tolist(), [ph(x) for x in t["query"]])
    return out


def load_phrase_models() -> dict:
    from gensim.models import KeyedVectors
    return {"M1p": WordVectors("M1p", Word2Vec.load(str(MODEL_DIR / M1P_FILE)).wv),
            "M2p": WordVectors("M2p", Word2Vec.load(str(MODEL_DIR / M2P_FILE)).wv),
            "GN": WordVectors("GN", KeyedVectors.load(str(MODEL_DIR / GN_FILE), mmap="r"),
                              lookup=gn_phrase_key)}


def _batches(n):
    return [slice(s, min(s + QUERY_BATCH, n)) for s in range(0, n, QUERY_BATCH)]


def run_phrase_retrieval() -> dict:
    """All phrase runs on the four test sets; returns statistics for the report."""
    phraser = load_phraser()
    queries = phrased_queries(phraser)
    models = load_phrase_models()
    stats = {"query_phrases": {}, "collections": {}, "expansions": []}
    for name, qs in queries.items():
        ph = [t for toks in qs.tokens for t in toks if "_" in t]
        stats["query_phrases"][name] = {
            "queries": len(qs.qids), "queries with a phrase": sum(any("_" in t for t in x) for x in qs.tokens),
            "phrase tokens": len(ph), "examples": ", ".join(pd.Series(ph).value_counts().index[:12])}

    for period in PERIODS:
        k = period[-1]
        t0 = time.perf_counter()
        docnos, docs = phrased_collection(period)
        bm25 = BM25Index(docs)
        stats["collections"][f"C{k}"] = {"seconds": round(time.perf_counter() - t0, 1),
                                         "vocabulary": len(bm25.vocab),
                                         "phrase terms": int(sum("_" in t for t in bm25.terms))}
        log(f"Phrased C{k}: |V| = {len(bm25.vocab):,}")
        for ts, qs in ((f"KI{k}", queries[f"KI{k}"]), (f"T-C{k}", queries["T"])):
            store = RunStore(ts, qs.qids, docnos)
            rank = []
            for b in _batches(len(qs.qids)):
                rank += top_k_rows(bm25.scores([bm25.plain_weights(t) for t in qs.tokens[b]]),
                                   positive_only=True)
            store.add("bm25-ph", rank)
            for mname, wv in models.items():
                dense = DenseIndex(wv, bm25, "tfidf")
                Q, has = dense.encode_queries(qs.tokens)
                rank = []
                for b in _batches(len(qs.qids)):
                    S = dense.scores(Q[b])
                    rank += [top_k(r) if h else EMPTY for r, h in zip(S, has[b])]
                store.add(f"dense-ph-{mname}", rank)
                exps = Expander(wv, bm25).expand(qs.tokens)
                for m in QE_M:
                    for lam in QE_LAMBDA:
                        rank = []
                        for b in _batches(len(qs.qids)):
                            W = [expanded_weights(t, e, m, lam) for t, e in zip(qs.tokens[b], exps[b])]
                            rank += top_k_rows(bm25.scores(W), positive_only=True)
                        store.add(f"qe-ph-{mname}-m{m}-l{lam}", rank)
                if ts.startswith("T"):
                    for qid, toks, e in zip(qs.qids, qs.tokens, exps):
                        stats["expansions"].append({"test set": ts, "model": mname, "qid": qid,
                                                    "query tokens": " ".join(toks),
                                                    "top-10 expansion": ", ".join(t for t, _ in e[:10])})
            store.save(suffix="_phrases")
            log(f"{ts}: {len(store.runs)} phrase runs")
        del bm25, docs
    return stats
