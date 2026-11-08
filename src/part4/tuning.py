"""
Part 4.3 - Tune on the past, test on the future.

For each model and each query type, the QE setting (m, lambda) and the linear
hybrid weight alpha are selected on the P1 test set (KI1 for known-item, T-C1 for
topic queries) by the primary metric (MRR@10 / MAP@100), and applied unchanged
to P2 (KI2 / T-C2). The "oracle" is the best setting chosen on P2 itself; the gap
is oracle - selected, measured on P2. Ties in the selection are broken by the
grid order (smaller m, smaller lambda, smaller alpha first), so selection is
deterministic.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import HYBRID_ALPHAS, PRIMARY, QE_LAMBDA, QE_M

PAIRS = {"ki": ("KI1", "KI2"), "topic": ("T-C1", "T-C2")}
COLORS = {"M1": "#2a78d6", "M2": "#eb6834", "M2s": "#1baf7a", "GN": "#eda100",
          "M1p": "#6250d6", "M2p": "#e87ba4"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"


def qe_grid(model: str, prefix: str = "qe") -> dict:
    return {f"m={m}, λ={lam}": f"{prefix}-{model}-m{m}-l{lam}" for m in QE_M for lam in QE_LAMBDA}


def alpha_grid(model: str) -> dict:
    return {f"α={a:.1f}": f"hyb-{model}-a{a:.1f}" for a in HYBRID_ALPHAS}


def select(d1, d2, grid: dict, metric: str) -> dict:
    m1 = {k: d1.mean(r, metric) for k, r in grid.items() if r in d1.run_names}
    m2 = {k: d2.mean(r, metric) for k, r in grid.items() if r in d2.run_names}
    sel = max(m1, key=lambda k: (m1[k], -list(grid).index(k)))
    ora = max(m2, key=lambda k: (m2[k], -list(grid).index(k)))
    return {"selected (on P1)": sel, "P1 score": m1[sel], "selected run": grid[sel],
            "P2 score (selected)": m2[sel], "oracle (on P2)": ora, "P2 score (oracle)": m2[ora],
            "gap to oracle": m2[ora] - m2[sel], "oracle run": grid[ora],
            "_grid_p1": m1, "_grid_p2": m2}


def tune_all(data: dict, qe_models, hyb_models, phrase_models=()) -> pd.DataFrame:
    rows = []
    for kind, (p1, p2) in PAIRS.items():
        metric = PRIMARY[kind]
        for method, models, gridf in (("QE", qe_models, qe_grid), ("Linear hybrid", hyb_models, alpha_grid),
                                      ("QE (phrases)", phrase_models,
                                       lambda m: qe_grid(m, "qe-ph"))):
            for model in models:
                grid = gridf(model)
                if not all(r in data[p1].run_names for r in grid.values()):
                    continue
                res = select(data[p1], data[p2], grid, metric)
                rows.append({"query type": kind, "method": method, "model": model,
                             "metric": metric, **res})
    return pd.DataFrame(rows)


def grid_table(tuned: pd.DataFrame, method: str) -> pd.DataFrame:
    """All grid values (P1 and P2) of one method, for the appendix tables."""
    rows = []
    for _, r in tuned[tuned["method"] == method].iterrows():
        for setting in r["_grid_p1"]:
            rows.append({"query type": r["query type"], "model": r["model"], "setting": setting,
                         "P1": r["_grid_p1"][setting], "P2": r["_grid_p2"][setting]})
    return pd.DataFrame(rows).set_index(["query type", "model", "setting"])


def alpha_plot(tuned: pd.DataFrame, path, fig_no: int) -> None:
    """Effectiveness against alpha, both periods, one panel per query type."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, kind in zip(axes, ("ki", "topic")):
        t = tuned[(tuned["method"] == "Linear hybrid") & (tuned["query type"] == kind)]
        for _, r in t.iterrows():
            col = COLORS[r["model"]]
            for per, ls, key in (("P1", "-", "_grid_p1"), ("P2", "--", "_grid_p2")):
                ys = [r[key][f"α={a:.1f}"] for a in HYBRID_ALPHAS]
                ax.plot(HYBRID_ALPHAS, ys, ls, color=col, lw=2, marker="o" if per == "P1" else "s",
                        ms=4, label=f"{r['model']} – {per}")
            a_sel = float(r["selected (on P1)"].split("=")[1])
            ax.axvline(a_sel, color=col, lw=0.8, alpha=0.5)
        p1, p2 = PAIRS[kind]
        ax.set_title(f"{'Known-item' if kind == 'ki' else 'Topic'} queries ({p1} solid, {p2} dashed)",
                     loc="left", fontsize=11, color=INK)
        ax.set_xlabel("α  (0 = dense only, 1 = BM25 only)", color=INK2)
        ax.set_ylabel(PRIMARY[kind], color=INK2)
        ax.grid(True, color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"Figure {fig_no}. Linear hybrid: effectiveness against α on P1 and P2 "
                 "(thin vertical lines: α selected on P1)", fontsize=12, color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)
