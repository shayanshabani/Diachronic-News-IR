"""
Part 2.8 - Emerging words and temporal analogies.

(a) The most frequent P2 words that are not in M1's vocabulary (i.e. occur fewer
    than min_count = 10 times in P1).
(b) Temporal analogues (Szymanski 2017): for a P2 word w, the M1 words closest
    to M2[w] (same space by continued training) and to M2s[w] R (Procrustes-
    aligned), excluding w itself - "what played this role in 2005-2014?".

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import pandas as pd

from part2.space import Space


def emerging_words(m1: Space, m2s_kv, counts: dict, n: int = 20) -> pd.DataFrame:
    """Top-n P2 words by P2 frequency that are absent from M1's vocabulary."""
    rows = []
    for w in m2s_kv.index_to_key:                      # sorted by P2 frequency
        if w not in m1:
            rows.append({"word": w, "freq_P2": int(m2s_kv.get_vecattr(w, "count")),
                         "freq_P1": int(counts["P1"].get(w, 0))})
            if len(rows) == n:
                break
    df = pd.DataFrame(rows)
    df.index = range(1, len(df) + 1)
    df.index.name = "rank"
    return df


def temporal_analogues(words, m1: Space, m2: Space, m2s_aligned: Space,
                       counts: dict, k: int = 5) -> pd.DataFrame:
    rows = []
    for w in words:
        row = {"word": w, "freq_P1": int(counts["P1"].get(w, 0)),
               "freq_P2": int(counts["P2"].get(w, 0)), "in M1 vocab": w in m1}
        if w in m2:
            row["M1 words closest to M2[w]"] = ", ".join(
                f"{x} ({s:.2f})" for x, s in m1.nearest(m2[w], k, exclude=[w]))
        if w in m2s_aligned:
            row["M1 words closest to M2s[w] R"] = ", ".join(
                f"{x} ({s:.2f})" for x, s in m1.nearest(m2s_aligned[w], k, exclude=[w]))
        rows.append(row)
    return pd.DataFrame(rows).set_index("word")
