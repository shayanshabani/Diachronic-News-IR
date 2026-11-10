"""
CS533 Assignment 1 - Mohammadshayan Shabani (22601496) - m.shabani@bilkent.edu.tr

Part 1.4: write corpus_P1.txt and corpus_P2.txt, one tokenised article per
line (stop words kept), using all cleaned articles of each period.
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
