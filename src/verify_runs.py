"""CS533 Assignment 1 — Mohammadshayan Shabani — m.shabani@bilkent.edu.tr

Score the submitted TREC files against the official judgments. Run from the
repository root with python src/verify_runs.py after Part 4.
"""
import csv
from collections import defaultdict

import numpy as np
import pytrec_eval

from config import OFFICIAL_TC_DIR, PART4_RESULTS, TEST_SETS, TOP_K, TREC_RUNS_DIR


def read_ranking(path, qids, documents):
    ranking = defaultdict(dict)
    for line in path.read_text().splitlines():
        qid, iteration, docno, rank, score, tag = line.split()
        docs = ranking[qid]
        if (qid not in qids or iteration != "Q0" or docno not in documents or docno in docs
                or int(rank) != len(docs) + 1
                or (docs and float(score) >= next(reversed(docs.values())))
                or tag != path.stem):
            raise ValueError(f"Invalid entry in {path.name}: {line}")
        docs[docno] = float(score)
    if ranking.keys() != qids or any(len(docs) != TOP_K for docs in ranking.values()):
        raise ValueError(f"Incomplete rankings in {path.name}")
    return dict(ranking)


def verify(test_set, period, kind):
    with (OFFICIAL_TC_DIR / f"collection_{period}.tsv").open() as f:
        documents = {r["docno"] for r in csv.DictReader(f, delimiter="\t")}
    topic = kind == "topic"
    queries_file = "topics.tsv" if topic else f"queries_ki_{period}.tsv"
    with (OFFICIAL_TC_DIR / queries_file).open() as f:
        qids = {r["tid" if topic else "qid"] for r in csv.DictReader(f, delimiter="\t")}
    qrels = defaultdict(dict)
    with (OFFICIAL_TC_DIR / f"qrels_{'topics' if topic else 'ki'}_{period}.txt").open() as f:
        for line in f:
            qid, _, docno, rel = line.split()
            qrels[qid][docno] = int(rel)
    measures = {"P.10,100", "map_cut.100"} if topic else {"recip_rank", "success.1,10", "recall.100"}
    evaluator = pytrec_eval.RelevanceEvaluator(dict(qrels), measures)
    with (PART4_RESULTS / f"main_{test_set}_raw.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        path = TREC_RUNS_DIR / test_set / (row["run"] + ".run")
        per_query = evaluator.evaluate(read_ranking(path, qids, documents))
        if per_query.keys() != qids:
            raise ValueError(f"Evaluator skipped queries in {path.name}")
        scores = defaultdict(list)
        for qid, ref in per_query.items():
            if topic:
                count = sum(rel > 0 for rel in qrels[qid].values())
                scores["P@10"].append(ref["P_10"])
                scores["P@100"].append(ref["P_100"])
                scores["MAP@100"].append(ref["map_cut_100"] * count / min(count, TOP_K))
            else:
                rr = ref["recip_rank"]
                scores["MRR@10"].append(rr if rr >= 0.1 else 0)
                for metric, key in [("Success@1", "success_1"), ("Success@10", "success_10"),
                                    ("Recall@100", "recall_100")]:
                    scores[metric].append(ref[key])
        for metric, values in scores.items():
            if abs(np.mean(values) - float(row[metric])) > 1e-10:
                raise ValueError(f"{test_set}/{path.name}: {metric} differs from main table")
    print(f"{test_set}: verified {len(rows)} runs, {len(qids)} queries, {TOP_K} documents each")


if __name__ == "__main__":
    for test_set, (period, kind) in TEST_SETS.items():
        verify(test_set, period, kind)
