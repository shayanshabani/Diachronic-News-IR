"""
Part 3 - Loading the official test collection with document text.

The official files (data/nyt-tc-2026/) contain ids and labels only; the text of
a document is obtained by joining on web_url with the cleaned articles of Part 1.
Documents and queries go through the SAME tokeniser (preprocessing.tokenize)
with stop-word removal (the "retrieval" token stream, used by every model of
Part 3, lexical and dense alike).

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
from dataclasses import dataclass
from functools import partial

import pandas as pd

from config import CLEAN_PARQUET, OFFICIAL_TC_DIR, TEST_SETS
from preprocessing import tokenize
from utils import parallel_map

retrieval_tokens = partial(tokenize, remove_stopwords=True)


@dataclass
class Collection:
    period: str
    name: str                 # "C1" / "C2"
    docnos: list              # docno of document i
    years: pd.Series
    tokens: list              # retrieval tokens of document i


@dataclass
class QuerySet:
    name: str                 # "KI1", "KI2", "T"
    qids: list
    texts: list
    tokens: list              # retrieval tokens of each query
    years: list = None        # publication year of the target (known-item only)
    targets: list = None      # docno of the target article (known-item only)


def load_collection(period: str) -> Collection:
    k = period[-1]
    coll = pd.read_csv(OFFICIAL_TC_DIR / f"collection_{period}.tsv", sep="\t")
    clean = pd.read_parquet(CLEAN_PARQUET, columns=["web_url", "text"])
    df = coll.merge(clean, on="web_url", how="left", validate="one_to_one")
    missing = int(df["text"].isna().sum())
    if missing:
        raise ValueError(f"{missing} documents of C{k} have no text in {CLEAN_PARQUET}")
    toks = parallel_map(retrieval_tokens, df["text"].tolist())
    return Collection(period, f"C{k}", df["docno"].tolist(), df["year"], toks)


def load_known_item_queries(period: str) -> QuerySet:
    k = period[-1]
    q = pd.read_csv(OFFICIAL_TC_DIR / f"queries_ki_{period}.tsv", sep="\t")
    return QuerySet(f"KI{k}", q["qid"].tolist(), q["query"].tolist(),
                    [retrieval_tokens(t) for t in q["query"]], q["year"].tolist(),
                    q["docno"].tolist())


def load_topic_queries() -> QuerySet:
    t = pd.read_csv(OFFICIAL_TC_DIR / "topics.tsv", sep="\t")
    return QuerySet("T", t["tid"].tolist(), t["query"].tolist(),
                    [retrieval_tokens(x) for x in t["query"]])


def queries_for(test_set: str) -> QuerySet:
    period, kind = TEST_SETS[test_set]
    return load_known_item_queries(period) if kind == "ki" else load_topic_queries()


def test_sets_of(period: str) -> list:
    return [name for name, (p, _) in TEST_SETS.items() if p == period]
