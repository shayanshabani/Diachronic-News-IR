"""
Part 1.4 - Split into periods and write the Word2Vec training corpora.

  P1: 2005 <= year <= 2014  -> data/corpora/corpus_P1.txt
  P2: 2015 <= year <= 2025  -> data/corpora/corpus_P2.txt

One preprocessed article per line (tokens separated by single spaces, stop words
kept), which is the format gensim's `corpus_file=` training expects. ALL cleaned
articles of a period are used (no down-sampling). Articles are written in the
cleaned file order.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import pandas as pd

from config import CORPUS_DIR, PERIODS
from utils import log


def corpus_path(period: str):
    return CORPUS_DIR / f"corpus_{period}.txt"


def write_corpora(df: pd.DataFrame) -> pd.DataFrame:
    """Write one corpus file per period and return #articles / #tokens per corpus
    (counted from the written files, so the numbers describe exactly what
    Word2Vec will read)."""
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for period in PERIODS:
        lines = df.loc[df["period"] == period, "tokens"]
        lines = lines[lines.str.len() > 0]           # never write empty lines
        path = corpus_path(period)
        with open(path, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(line + "\n")
        # re-read the file to count what was actually written
        n_lines, n_tokens = 0, 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                n_lines += 1
                n_tokens += len(line.split())
        rows.append({"corpus": path.name, "period": period,
                     "years": f"{PERIODS[period][0]}-{PERIODS[period][1]}",
                     "articles": n_lines, "tokens": n_tokens,
                     "size_MB": round(path.stat().st_size / 2**20, 1)})
        log(f"Wrote {path} ({n_lines:,} articles, {n_tokens:,} tokens)")
    return pd.DataFrame(rows).set_index("corpus")
