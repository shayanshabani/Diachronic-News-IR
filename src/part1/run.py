"""
CS533 Assignment 1 - Mohammadshayan Shabani (22601496) - m.shabani@bilkent.edu.tr

Part 1 driver: runs 1.1 to 1.5 and writes everything to results/part1/.
"""
import json

import pandas as pd

from config import PART1_RESULTS as OUT
from config import PERIODS
from part1 import cleaning, corpora, data, preprocess, test_collection as tc
from utils import log, save_json, save_table, timer


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}

    # ------------------------------------------------------------------ 1.1
    log("=== 1.1 Load and describe the data ===")
    raw = data.load_raw()
    summary["1.1_raw"] = data.describe_data(raw, OUT, tag="raw")

    # ------------------------------------------------------------------ 1.2
    log("=== 1.2 Clean ===")
    clean, clean_report = cleaning.clean(raw)
    del raw
    summary["1.2_cleaning"] = clean_report
    save_table(pd.Series(clean_report, name="value").to_frame(), OUT, "cleaning_report")
    # the 1.1 tables are also produced for the cleaned data (used by later parts)
    summary["1.1_clean"] = data.describe_data(clean, OUT, tag="clean")

    # ------------------------------------------------------------------ 1.3
    log("=== 1.3 Preprocess ===")
    clean = preprocess.tokenize_articles(clean)
    examples = preprocess.before_after_examples(clean)
    save_json(examples, OUT, "before_after_examples")
    with timer("Token statistics"):
        save_table(preprocess.token_stats(clean), OUT, "token_stats_per_period")
    save_table(preprocess.empty_after_tokenization(clean), OUT, "empty_after_tokenization")
    summary["1.3_us_counts"] = preprocess.acronym_vs_pronoun_us(clean)
    summary["1.3_stopwords"] = tc.stopword_list_info()

    # ------------------------------------------------------------------ 1.4
    log("=== 1.4 Write the training corpora ===")
    save_table(corpora.write_corpora(clean), OUT, "corpora")

    # ------------------------------------------------------------------ 1.5
    log("=== 1.5 Build the time-split test collection ===")
    with timer("Building test collection"):
        mine = tc.build_test_collection(clean)
    tc.write_test_collection(mine)
    summary["1.5_eligible_known_items"] = {p: v["n_eligible"] for p, v in mine.items()}
    diff = tc.compare_with_official()
    save_table(diff, OUT, "official_comparison")
    summary["1.5_total_differences"] = int(diff["differing_lines"].sum())
    log(f"Differences with the official files: {summary['1.5_total_differences']}")

    # From here on: OFFICIAL files only (as required for comparability)
    off = {p: tc.load_official(p) for p in PERIODS}
    save_table(tc.collection_sizes(off), OUT, "collection_sizes")
    save_table(tc.topic_distribution(off), OUT, "topic_distribution")
    save_table(tc.query_length_stats(off), OUT, "query_length_stats")
    save_table(tc.example_queries(off), OUT, "example_queries")
    with timer("Query-term coverage"):
        cov, cov_year, missing = tc.query_term_coverage(off, clean)
    save_table(cov, OUT, "query_term_coverage")
    save_table(cov_year, OUT, "query_term_coverage_by_year")
    save_table(missing, OUT, "most_missing_query_terms", index=False)
    save_table(tc.target_text_stats(off, clean), OUT, "target_article_length")
    with timer("Slug style per year"):
        save_table(tc.slug_style_by_year(clean, off), OUT, "slug_style_by_year")
    with timer("Preprocessing ablation"):
        abl, abl_ex = tc.preprocessing_ablation(off, clean)
    save_table(abl, OUT, "preprocessing_ablation")
    save_table(abl_ex, OUT, "preprocessing_ablation_examples")

    save_json(summary, OUT, "summary")
    log(f"Part 1 done. Results in {OUT}")
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("1.1")},
                     indent=2, default=str))
