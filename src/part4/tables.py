"""
Part 4.2 - Main results tables, with paired randomisation tests against BM25.

Every cell is the mean over ALL queries of the test set. A run that differs
significantly from BM25 on that metric (two-sided paired randomisation test,
10,000 sign flips, p < 0.05) is marked ▲ (better) or ▼ (worse). Because a table
tests many runs, the primary metric is also given with its p-value and with a
Holm-Bonferroni correction over the rows of the table.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import numpy as np
import pandas as pd

from config import KI_METRICS, PRIMARY, SIGNIFICANCE, TOPIC_METRICS
from part4.significance import randomisation_test


def holm(pvals: pd.Series, alpha: float = SIGNIFICANCE) -> pd.Series:
    """Holm-Bonferroni: True where the null hypothesis is rejected."""
    p = pvals.dropna().sort_values()
    m, reject, stop = len(p), {}, False
    for i, (k, v) in enumerate(p.items()):
        stop = stop or v > alpha / (m - i)
        reject[k] = not stop
    return pd.Series(reject).reindex(pvals.index).fillna(False)


def results_table(d, rows: list) -> tuple:
    """rows: [(group, display name, run name)]. Returns (raw numbers, formatted
    markdown-ready table)."""
    metrics = KI_METRICS if d.kind == "ki" else TOPIC_METRICS
    prim = PRIMARY[d.kind]
    raw, fmt = [], []
    for group, name, run in rows:
        if run not in d.run_names:
            continue
        r = {"group": group, "system": name, "run": run}
        f = {"group": group, "system": name}
        for m in metrics:
            a, b = d.scores(run, m), d.scores("bm25", m)
            mean = float(a.mean())
            p = np.nan if run == "bm25" else randomisation_test(a, b)
            r[m], r[f"p {m}"] = mean, p
            mark = "" if run == "bm25" or p >= SIGNIFICANCE else ("▲" if mean > b.mean() else "▼")
            f[m] = f"{mean:.4f}{mark}"
        raw.append(r)
        fmt.append(f)
    raw = pd.DataFrame(raw).set_index("system")
    fmt = pd.DataFrame(fmt).set_index("system")
    raw[f"Holm {prim}"] = holm(raw[f"p {prim}"])
    fmt[f"p ({prim})"] = raw[f"p {prim}"].map(lambda p: "–" if np.isnan(p) else
                                              ("<0.0001" if p < 1e-4 else f"{p:.4f}"))
    fmt[f"Holm ({prim})"] = [("–" if s == "BM25" else ("sig." if h else "n.s."))
                             for s, h in zip(fmt.index, raw[f"Holm {prim}"])]
    return raw, fmt
