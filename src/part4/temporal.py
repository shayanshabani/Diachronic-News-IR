"""
CS533 Assignment 1 - Mohammadshayan Shabani (22601496) - m.shabani@bilkent.edu.tr

Part 4.4: period x model tables, paired tests between models, and the
MRR@10 per publication year plot.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import PRIMARY
from part4.significance import randomisation_test
from part4.tuning import COLORS, GRID, INK, INK2, PAIRS


def generalisation_table(data: dict, systems: dict) -> pd.DataFrame:
    """systems: {(method, model): {test set: run}}; one row per system,
    columns per test set: score and difference to BM25."""
    rows = []
    for (method, model), runs in systems.items():
        r = {"method": method, "model": model}
        for kind, (p1, p2) in PAIRS.items():
            m = PRIMARY[kind]
            for per, ts in (("P1", p1), ("P2", p2)):
                run = runs.get(ts)
                if run is None or run not in data[ts].run_names:
                    continue
                v = data[ts].mean(run, m)
                r[f"{m} {per}"] = v
                r[f"{m} {per} − BM25"] = v - data[ts].mean("bm25", m)
        rows.append(r)
    return pd.DataFrame(rows).set_index(["method", "model"])


def paired_comparisons(data: dict, comps: list) -> pd.DataFrame:
    """comps: [(question, test set, run A, run B)] -> means, difference, p."""
    rows = []
    for question, ts, a, b in comps:
        d = data[ts]
        m = PRIMARY[d.kind]
        sa, sb = d.scores(a, m), d.scores(b, m)
        rows.append({"question": question, "test set": ts, "A": a, "B": b, "metric": m,
                     "A mean": sa.mean(), "B mean": sb.mean(), "A − B": sa.mean() - sb.mean(),
                     "p (randomisation)": randomisation_test(sa, sb), "queries": len(sa)})
    return pd.DataFrame(rows)


def per_year(d, runs: dict, metric: str = "MRR@10") -> pd.DataFrame:
    years = pd.Series(d.queries.years, index=d.queries.qids, name="year")
    out = pd.DataFrame({name: d.scores(run, metric) for name, run in runs.items()}).join(years)
    g = out.groupby("year")
    t = g.mean()
    t["queries"] = g.size()
    return t


def per_year_plot(tables: dict, path) -> None:
    """tables: {test set: per_year table}."""
    fig, axes = plt.subplots(1, len(tables), figsize=(7 * len(tables), 5.2), squeeze=False)
    for ax, (ts, t) in zip(axes[0], tables.items()):
        x = list(range(len(t)))
        styles = {"M1": ("-", "o"), "M2": ("-", "s"), "M2s": ("--", "^"), "GN": ("-.", "D")}
        for name in [c for c in t.columns if c != "queries"]:
            model = name.split()[-1]
            if name == "BM25":
                ax.plot(x, t[name], color=INK, lw=2, ls=":", marker="D", ms=4, label="BM25")
            else:
                ls, mk = styles.get(model, ("-", "o"))
                ax.plot(x, t[name], color=COLORS.get(model, INK2), lw=2, ls=ls, marker=mk, ms=4,
                        label=name)
        # years without queries (KI1 has none in 2007-2010): mark the jump on the axis
        years = list(t.index)
        for i in range(1, len(years)):
            if years[i] - years[i - 1] > 1:
                ax.axvline(i - 0.5, color=INK2, lw=0.8, ls=(0, (2, 3)))
                lo, hi = ax.get_ylim()
                ax.text(i - 0.45, hi - 0.02 * (hi - lo), f"no queries {years[i - 1] + 1}-{years[i] - 1}",
                        fontsize=7, color=INK2, va="top", ha="left", rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{y}\n(n={n})" for y, n in zip(t.index, t["queries"])], fontsize=8)
        ax.set_title(f"{ts}: MRR@10 per publication year of the target", loc="left", fontsize=11, color=INK)
        ax.set_ylabel("MRR@10", color=INK2)
        ax.grid(True, color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)
