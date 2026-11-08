"""
Driver for the phrase-detection bonus.

    python src/main.py phrases [--retrain]

Learns the phraser, writes the phrased corpora, trains M1p / M2p (skipped if
they exist) and produces the phrase runs for Part 4 (data/runs/*_phrases.parquet).
Tables go to results/phrases/.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import json

import pandas as pd

from config import MODEL_DIR, M1P_FILE, RESULTS_DIR
from phrases.retrieval import run_phrase_retrieval
from phrases.train import load_phraser, train_all
from utils import log, save_json, save_table

OUT = RESULTS_DIR / "phrases"


def run(retrain: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train_log = train_all(retrain=retrain)

    # what the phraser learned
    phraser = load_phraser()
    from gensim.models import Word2Vec
    m1p = Word2Vec.load(str(MODEL_DIR / M1P_FILE)).wv
    phrases = [w for w in m1p.index_to_key if "_" in w][:40]
    save_table(pd.DataFrame({"most frequent phrase tokens in M1p": [", ".join(phrases)]}),
               OUT, "top_phrases", index=False)
    rows = []
    for p in ["middle_east", "latin_america", "real_estate", "personal_finance",
              "new_york", "social_distancing", "white_house", "supreme_court"]:
        if p in m1p.key_to_index:
            rows.append({"phrase": p, "M1p: 8 nearest neighbours":
                         ", ".join(w for w, _ in m1p.most_similar(p, topn=8))})
    save_table(pd.DataFrame(rows).set_index("phrase"), OUT, "phrase_neighbours_M1p")

    stats = run_phrase_retrieval()
    save_table(pd.DataFrame(stats["query_phrases"]).T, OUT, "query_phrases")
    save_table(pd.DataFrame(stats["collections"]).T, OUT, "phrased_collections")
    save_table(pd.DataFrame(stats["expansions"]).set_index(["test set", "model", "qid"]),
               OUT, "topic_expansions")
    save_json({"training": train_log, "phraser_entries": len(phraser.phrasegrams),
               "collections": stats["collections"]}, OUT, "summary")
    log(f"Phrase bonus done. Tables in {OUT}")
    print(json.dumps(train_log, indent=2))
