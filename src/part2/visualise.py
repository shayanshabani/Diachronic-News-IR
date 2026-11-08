"""
Part 2.7 - Visualising drift, plus a summary scatter of the drift measures.

For a word w: its M1 vector, its M2 vector, its 8 nearest neighbours in M1 (with
their M1 vectors) and in M2 (with their M2 vectors), projected to 2-D with PCA
fitted on exactly these vectors, and an arrow from M1[w] to M2[w].

Projection choice: PCA (justified in the report). It is linear, so the relative
position of the two copies of w and their neighbourhoods is preserved up to the
discarded dimensions, the arrow is a true projection of M2[w] - M1[w], and the
result is deterministic. t-SNE on ~18 points is ill-posed (perplexity must be
tiny), distorts distances and is random-seed dependent.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

# Colours: validated categorical slots 1 (blue) and 2 (orange) of the reference
# palette; text stays in neutral ink.
C_P1, C_P2 = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"


def _place_labels(ax, items, fontsize=8):
    """Write text labels next to points, nudging a label downwards/upwards
    until it does not overlap one already placed (a tiny 'repel' without
    extra dependencies). items: [(x, y, text, kwargs)] in placement order.
    Overlap is checked in axes-fraction units after the limits are final."""
    ax.figure.canvas.draw()                       # fix the axis limits
    to_ax = ax.transAxes.inverted()
    dpi = ax.figure.dpi
    ax_w_pt, ax_h_pt = ax.bbox.width * 72 / dpi, ax.bbox.height * 72 / dpi
    placed = []
    for x, y, text, kw in items:
        px, py = to_ax.transform(ax.transData.transform((x, y)))
        fs = kw.get("fontsize", fontsize)
        w = 0.62 * fs * len(text) / ax_w_pt          # label size in axes fractions
        h = 1.25 * fs / ax_h_pt
        lx, ly = px + 0.012, py + 0.008
        for k in range(1, 30):
            if not any(lx < qx + qw and qx < lx + w and abs(ly - qy) < h
                       for qx, qy, qw in placed):
                break
            ly = py + 0.008 + (h * ((k + 1) // 2)) * (1 if k % 2 else -1)
        placed.append((lx, ly, w))
        if abs(ly - (py + 0.008)) > 1e-9:         # leader line for moved labels
            ax.plot([px, lx], [py, ly + h / 3], transform=ax.transAxes,
                    color=GRID, lw=0.7, zorder=2)
        ax.text(lx, ly, text, transform=ax.transAxes, fontsize=fontsize,
                color=INK2, zorder=6, **{k: v for k, v in kw.items() if k != "fontsize"})


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def drift_panel(ax, word, m1, m2, n1, n2):
    """One 2-D drift plot. m1/m2: Space objects; n1/n2: neighbour word lists."""
    labels = [word] + n1 + [word] + n2
    model = ["M1"] + ["M1"] * len(n1) + ["M2"] + ["M2"] * len(n2)
    vecs = np.stack([m1[word]] + [m1[w] for w in n1] + [m2[word]] + [m2[w] for w in n2])
    pca = PCA(n_components=2, random_state=0).fit(vecs)
    xy = pca.transform(vecs)
    i1, i2 = 0, 1 + len(n1)

    items = []
    # the word itself, in both periods (labels placed first)
    for i, col, mk, tag in ((i1, C_P1, "o", "2005-14"), (i2, C_P2, "s", "2015-25")):
        ax.scatter(*xy[i], s=130, color=col, marker=mk, edgecolor=INK, linewidth=1.2, zorder=4)
        items.append((*xy[i], f"{word} ({tag})", {"fontsize": 10, "fontweight": "bold"}))
    for i, (lab, m) in enumerate(zip(labels, model)):
        if i in (i1, i2):
            continue
        col = C_P1 if m == "M1" else C_P2
        ax.scatter(*xy[i], s=36, color=col, marker="o" if m == "M1" else "s",
                   edgecolor="white", linewidth=1.2, zorder=3)
        items.append((*xy[i], lab, {}))
    ax.annotate("", xy=xy[i2], xytext=xy[i1],
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, shrinkA=8, shrinkB=8),
                zorder=5)
    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ev[0]:.0%} of variance)", fontsize=8, color=INK2)
    ax.set_ylabel(f"PC2 ({ev[1]:.0%} of variance)", fontsize=8, color=INK2)
    ax.set_title(f'"{word}":  cos(M1, M2) = {float(m1[word] @ m2[word]):.2f}',
                 fontsize=11, color=INK, loc="left")
    _style(ax)
    ax.margins(0.18)
    _place_labels(ax, items)


def drift_figure(words, m1, m2, nbrs1, nbrs2, path, fig_no: int = 2):
    """2x2 grid of drift plots (one per word)."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for ax, w in zip(axes.flat, words):
        drift_panel(ax, w, m1, m2, nbrs1[w], nbrs2[w])
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=C_P1, markersize=8, label="M1 vector (P1, 2005-2014)"),
        plt.Line2D([], [], marker="s", ls="", color=C_P2, markersize=8, label="M2 vector (P2, 2015-2025)"),
    ]
    fig.suptitle(f"Figure {fig_no}. Semantic drift: each word and its 8 nearest neighbours in M1 and M2 "
                 "(PCA fitted per panel)", fontsize=12, color=INK, y=0.99)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=2,
               frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def measures_scatter(targets, background, path, fig_no: int = 3):
    """cos_cont vs cos_align: target words over a background sample of ordinary
    words; marker size = NN@10."""
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(background["cos_cont"], background["cos_align"], s=6, color=GRID,
               label=f"random sample of {len(background):,} vocabulary words", zorder=1)
    groups = {"drift candidate": C_P2, "control": C_P1, "own": "#1baf7a"}
    items = []
    for g, col in groups.items():
        d = targets[targets["group"] == g]
        ax.scatter(d["cos_cont"], d["cos_align"], s=25 + 120 * d["nn10"], color=col,
                   edgecolor="white", linewidth=1, label=f"{g} words (size = NN@10)", zorder=3)
        items += [(r["cos_cont"], r["cos_align"], w, {}) for w, r in d.iterrows()]
    ax.set_xlabel("cos_cont = cos(M1[w], M2[w])   (lower = more drift)", color=INK2)
    ax.set_ylabel("cos_align = cos(M1[w], M2s[w] R)   (lower = more drift)", color=INK2)
    ax.set_title(f"Figure {fig_no}. Two drift measures for the target words", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    _place_labels(ax, items)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
