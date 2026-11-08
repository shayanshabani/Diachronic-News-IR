"""
Part 1.3 - Apply the tokenisation pipeline (src/preprocessing.py) to the cleaned
articles and produce what the report needs:

  * the tokenised articles (column `tokens`, a space-joined string) cached in
    data/articles_clean.parquet so later parts never re-tokenise;
  * two before/after examples;
  * number of tokens and distinct tokens per period (with and without stop words).

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
from collections import Counter

import pandas as pd

from config import CLEAN_PARQUET
from part1.data import add_time_columns
from preprocessing import STOP_WORDS, tokenize, tokenize_to_line
from utils import log, parallel_map, timer


# ---------------------------------------------------------------------------
# Tokenise the whole cleaned collection (parallel, ~1 min on 8 cores)
# ---------------------------------------------------------------------------
def tokenize_articles(df: pd.DataFrame) -> pd.DataFrame:
    """Add time columns and the `tokens` column, and cache the result."""
    df = add_time_columns(df)
    with timer(f"Tokenising {len(df):,} articles"):
        df["tokens"] = parallel_map(tokenize_to_line, df["text"].tolist())
    df.to_parquet(CLEAN_PARQUET)
    log(f"Saved cleaned + tokenised articles to {CLEAN_PARQUET}")
    return df


def load_clean() -> pd.DataFrame:
    """Load the cached cleaned + tokenised articles (built by Part 1)."""
    return pd.read_parquet(CLEAN_PARQUET)


# ---------------------------------------------------------------------------
# Before/after examples
# ---------------------------------------------------------------------------
def before_after_examples(df: pd.DataFrame, n: int = 2) -> list:
    """Pick deterministic examples that exercise the interesting rules:
    a dotted acronym, a curly-apostrophe possessive and a number."""
    text = df["text"]
    mask = (text.str.contains(r"\b[A-Z]\.[A-Z]\.", regex=True)    # acronym
            & text.str.contains("’s", regex=False)             # ’s possessive
            & text.str.contains(r"\d", regex=True)                  # digits
            & (text.str.len() < 450))                                # short enough to show
    rows = []
    # one example per period, to show the pipeline on both decades
    for period in ["P1", "P2"]:
        sub = df[mask & (df["period"] == period)].head(n // 2 if n > 1 else 1)
        for _, r in sub.iterrows():
            rows.append({
                "web_url": r["web_url"],
                "before": r["text"],
                "after (embedding corpus, stop words kept)": " ".join(tokenize(r["text"])),
                "after (lexical retrieval, stop words removed)":
                    " ".join(tokenize(r["text"], remove_stopwords=True)),
            })
    return rows


# ---------------------------------------------------------------------------
# Token statistics per period
# ---------------------------------------------------------------------------
def token_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Number of articles, tokens, and distinct tokens per period, for the
    embedding corpus (stop words kept) and for the lexical view (removed)."""
    rows = []
    for period, sub in df.groupby("period"):
        counts = Counter()
        for line in sub["tokens"]:
            counts.update(line.split())
        n_tokens = sum(counts.values())
        content = {t: c for t, c in counts.items() if len(t) > 1 and t not in STOP_WORDS}
        rows.append({
            "period": period,
            "articles": len(sub),
            "tokens": n_tokens,
            "distinct_tokens": len(counts),
            "tokens_per_article": round(n_tokens / len(sub), 1),
            "distinct_tokens_freq>=10": sum(1 for c in counts.values() if c >= 10),
            "tokens_no_stopwords": sum(content.values()),
            "distinct_no_stopwords": len(content),
        })
    out = pd.DataFrame(rows).set_index("period")
    out.loc["All"] = out.sum(numeric_only=True)
    # distinct counts are not additive -> recompute for the whole collection
    all_counts = Counter()
    for line in df["tokens"]:
        all_counts.update(line.split())
    out.loc["All", "distinct_tokens"] = len(all_counts)
    out.loc["All", "distinct_tokens_freq>=10"] = sum(1 for c in all_counts.values() if c >= 10)
    out.loc["All", "distinct_no_stopwords"] = sum(
        1 for t in all_counts if len(t) > 1 and t not in STOP_WORDS)
    out.loc["All", "tokens_per_article"] = round(out.loc["All", "tokens"] / out.loc["All", "articles"], 1)
    # every column except the ratio is a count -> keep integers in the tables
    return out.astype({c: int for c in out.columns if c != "tokens_per_article"})


def empty_after_tokenization(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaned articles that have NO token left (e.g. Korean/Chinese editions,
    whose script is outside [a-z0-9]). They cannot be written as a corpus line."""
    empty = df[df["tokens"].str.len() == 0]
    return empty[["web_url", "year", "period"]].assign(
        text_start=empty["text"].str.slice(0, 40))


def acronym_vs_pronoun_us(df: pd.DataFrame, sample: int = 100_000) -> dict:
    """Justification for keeping "us" as a content word: how often is "us" the
    country (U.S.) and how often the pronoun? Counted on a uniform sample."""
    s = df["text"].sample(min(sample, len(df)), random_state=42)
    return {
        "sample_articles": int(len(s)),
        "U.S. (dotted, upper case)": int(s.str.count(r"\bU\.S\.?").sum()),
        "US (upper case, no dots)": int(s.str.count(r"\bUS\b").sum()),
        "us (pronoun, lower case)": int(s.str.count(r"\bus\b").sum()),
        "Us (pronoun, sentence start)": int(s.str.count(r"\bUs\b").sum()),
    }
