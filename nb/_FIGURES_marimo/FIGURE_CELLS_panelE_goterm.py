"""
FIGURE_CELLS panel E -- 3T3 FLASH-seq rhythmic-gene polar plot.

Lifted from nb/3T3/go_term_nb.ipynb. Reads the genome-wide rhythmic-gene table
(experiments/flash_3t3_rgenes.py output), runs Enrichr (Reactome 2024) on the
non-clock rhythmic genes to colour them by pathway, and draws a polar
amplitude(log2FC)-vs-phase scatter with the clock genes as a reference.

This is the missing 'E' panel of FIGURE_CELLS_FISH. It is kept OUT of the marimo
batch (nb/_FIGURES_marimo/run_all_figures.sh) because the Enrichr call needs
network access; run it on its own when regenerating the panel:

    conda run -n torch python nb/_FIGURES_marimo/FIGURE_CELLS_panelE_goterm.py

Input  : results/unsync_cells/3T3/3t3_flash_rgenes_nokillamps.csv
Output : plot/FIGURES/FIGURE_CELLS_panelE.{pdf,svg}

`plot_panel_E(df, ax=...)` is factored out so the panel can later be drawn
directly into FIGURE_CELLS_FISH's axs['E'] (pass an existing polar axis).
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import gseapy as gp

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from paths import REPO

RUN_SUFFIX = "_nokillamps"  # 3T3 is always soft; only the kill_amps variant toggles
N_CATEGORIES = 5
CATEGORY_COLORS = [
    "#4e79a7",  # steel blue
    "#f28e2b",  # orange
    "#59a14f",  # green
    "#e15759",  # red-pink
    "#76b7b2",  # teal
    "#b07aa1",  # purple
    "#edc948",  # gold
]

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def load_rgenes():
    """Load the rhythmic-gene table and drop YFP / unannotated Ensembl IDs."""
    infile = REPO + f"results/unsync_cells/3T3/3t3_flash_rgenes{RUN_SUFFIX}.csv"
    df = pd.read_csv(infile)
    df["theta"] = df["phase"]
    df = df[~df["gene"].str.contains("YFP|ENSMUSG", regex=True)].copy()
    return df


def assign_categories(df):
    """Enrichr on the non-CCG rhythmic genes -> assign each to a top pathway.

    Returns (category_names, gene_to_category). Genes not in a selected pathway
    fall back to 'Other'; clock genes are tagged 'Clock reference' downstream.
    """
    non_ccg_df = df[~df["is_ccg"]].copy()
    non_ccg_genes = non_ccg_df["gene"].tolist()
    print(f"Running Enrichr on {len(non_ccg_genes)} non-CCG genes...")

    all_results = []
    for lib in ["Reactome_Pathways_2024"]:
        enr = gp.enrichr(
            gene_list=non_ccg_genes,
            gene_sets=[lib],
            organism="mouse",
            outdir=None,
            no_plot=True,
        )
        enr.results["Library"] = lib
        all_results.append(enr.results)
        n_sig = len(enr.results[enr.results["Adjusted P-value"] < 0.1])
        print(f"  {lib}: {n_sig} significant terms")

    if all_results:
        enr_df = pd.concat(all_results, ignore_index=True).sort_values(
            "Adjusted P-value"
        )
    else:
        enr_df = pd.DataFrame()
        print("WARNING: No enrichment results -- all genes will be 'Other'.")

    print("\nTop enriched terms (padj < 0.05):")
    sig = (
        enr_df[enr_df["Adjusted P-value"] < 0.05].head(20)
        if not enr_df.empty
        else pd.DataFrame()
    )
    for _, row in sig.iterrows():
        print(
            f"  padj={row['Adjusted P-value']:.2e}  {row['Overlap']:>5s}  "
            f"[{row['Library']}]  {row['Term']}"
        )
        print(f"    genes: {row['Genes']}")

    gene_to_category = {}
    assigned_upper = set()
    category_names = []

    if not enr_df.empty:
        sig_terms = enr_df[enr_df["Adjusted P-value"] < 0.05].copy()
        for _, row in sig_terms.iterrows():
            if len(category_names) >= N_CATEGORIES:
                break

            term_genes = set(row["Genes"].split(";"))
            new_genes = {g for g in term_genes if g.upper() not in assigned_upper}
            if len(new_genes) < 4:
                continue

            term_name = row["Term"]
            if " WP" in term_name:
                term_name = term_name.split(" WP")[0]
            if "(" in term_name and term_name.rstrip().endswith(")"):
                term_name = term_name.rsplit("(", 1)[0].strip()
            category_names.append(term_name)

            for g in new_genes:
                matches = non_ccg_df[non_ccg_df["gene"].str.upper() == g.upper()][
                    "gene"
                ]
                if not matches.empty:
                    gene_to_category[matches.iloc[0]] = term_name
                    assigned_upper.add(g.upper())

    print(f"\nSelected {len(category_names)} pathway categories:")
    for i, name in enumerate(category_names):
        n = sum(1 for v in gene_to_category.values() if v == name)
        print(f"  [{i + 1}] {name} ({n} genes)")

    return category_names, gene_to_category


# ───────────────────────── gene-label placement strategies ─────────────────────
# Each strategy receives the polar `ax`, a list of label records (gene/theta/r/
# color/fw), the radial axis limit and the gene-label font size, and draws the
# gene names. Selected via the `labels=` arg of plot_panel_E so the different
# placements can be compared:
#   "default"               radial offset + straight connector (original)
#   "adjusttext"            adjustText run directly on the polar axis (naive)
#   "adjusttext_cartesian"  adjustText on a size-matched Cartesian twin, mapped
#                           back to polar (recommended; respects real geometry)
#   "polar"                 scritmo.plot.utils.adjust_polar_text (Andrea's helper)
#   "ring"                  push labels onto the outer rim, de-collided in angle
#   "none"                  no labels
LABEL_FONTSIZE = 6.5  # default; override per-call with plot_panel_E(label_fontsize=...)


def _label_records(df, label_genes, cat_style):
    recs = []
    for gene in label_genes:
        row = df[df["gene"] == gene]
        if row.empty:
            continue
        row = row.iloc[0]
        st = cat_style.get(row["category"], cat_style["Other"])
        recs.append(
            dict(
                gene=gene,
                theta=row["theta"],
                r=row["log2fc"],
                color=st["color"],
                fw="bold" if row["category"] == "Clock reference" else "normal",
            )
        )
    return recs


def _labels_default(ax, recs, r_max, fontsize=LABEL_FONTSIZE, r_offset=0.35):
    for d in recs:
        r_txt = min(d["r"] + r_offset, r_max - 0.05)
        ax.plot(
            [d["theta"], d["theta"]], [d["r"], r_txt],
            color="#aaaaaa", lw=0.4, zorder=8, solid_capstyle="round",
        )
        ax.text(
            d["theta"], r_txt, d["gene"], fontsize=fontsize,
            fontstyle="italic", color=d["color"], fontweight=d["fw"],
            ha="center", va="bottom", zorder=11,
        )


def _labels_adjusttext(ax, recs, r_max, fontsize=LABEL_FONTSIZE):
    """Naive: let adjustText move text in the polar (theta, r) data space."""
    from adjustText import adjust_text

    texts = [
        ax.text(
            d["theta"], d["r"], d["gene"], fontsize=fontsize,
            fontstyle="italic", color=d["color"], fontweight=d["fw"],
            ha="center", va="center", zorder=11,
        )
        for d in recs
    ]
    adjust_text(
        texts, ax=ax,
        arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.4),
        expand=(1.3, 1.5),
    )


def _labels_adjusttext_cartesian(ax, recs, r_max, fontsize=LABEL_FONTSIZE):
    """Project to a size-matched Cartesian twin, run adjustText, map back to polar.

    Same idea as adjust_polar_text but keeps the per-gene colour / weight styling.
    """
    from adjustText import adjust_text

    if not recs:
        return
    theta = np.array([d["theta"] for d in recs])
    r = np.array([d["r"] for d in recs])
    # polar with North=0, clockwise -> Cartesian
    x = r * np.sin(theta)
    y = r * np.cos(theta)

    bbox = ax.get_position()
    fw_in, fh_in = ax.figure.get_size_inches()
    w_in = max(bbox.width * fw_in, 1.0)
    h_in = max(bbox.height * fh_in, 1.0)
    fig_t, ax_t = plt.subplots(figsize=(w_in, h_in))
    lim = max(r.max(), 1e-6) * 1.5
    ax_t.set_xlim(-lim, lim)
    ax_t.set_ylim(-lim, lim)

    texts = []
    for xi, yi, d in zip(x, y, recs):
        ha = "left" if xi >= 0 else "right"
        va = "bottom" if yi >= 0 else "top"
        texts.append(
            ax_t.text(
                xi, yi, d["gene"], ha=ha, va=va, fontsize=fontsize,
                fontstyle="italic", fontweight=d["fw"], color=d["color"],
            )
        )
    fig_t.canvas.draw()  # realise a renderer so text extents are finite
    # the original dot positions repel the labels; pull each label back toward it
    adjust_text(texts, x=x, y=y, ax=ax_t, expand=(1.3, 1.5))

    for i, t in enumerate(texts):
        xa, ya = t.get_position()
        r_adj = np.hypot(xa, ya)
        theta_adj = np.arctan2(xa, ya)
        ax.text(
            theta_adj, r_adj, t.get_text(),
            ha=t.get_horizontalalignment(), va=t.get_verticalalignment(),
            fontsize=fontsize, fontstyle="italic",
            fontweight=recs[i]["fw"], color=recs[i]["color"], zorder=100,
        )
        ax.annotate(
            "", xy=(theta[i], r[i]), xytext=(theta_adj, r_adj),
            arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.4), zorder=99,
        )
    plt.close(fig_t)


def _labels_polar(ax, df, label_genes, fontsize=LABEL_FONTSIZE):
    """Use Andrea's scritmo.plot.utils.adjust_polar_text helper as-is."""
    from scritmo.plot.utils import adjust_polar_text

    sub = (
        df[df["gene"].isin(label_genes)][["gene", "theta", "log2fc"]]
        .copy()
        .set_index("gene")
    )
    adjust_polar_text(
        sub, theta_col="theta", r_col="log2fc", ax=ax, fontsize=fontsize,
        arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.4),
    )


def _labels_ring(ax, recs, r_max, fontsize=LABEL_FONTSIZE):
    """Push every label onto the outer rim, then de-collide them in angle."""
    if not recs:
        return
    recs = sorted(recs, key=lambda d: d["theta"] % (2 * np.pi))
    adj = np.array([d["theta"] % (2 * np.pi) for d in recs])
    n = len(adj)
    min_gap = 2 * np.pi / 42  # ~8.5 deg minimum angular separation on the rim
    # relax: sweep forward enforcing the gap, then pull back any wrap overflow
    for _ in range(200):
        for i in range(1, n):
            if adj[i] - adj[i - 1] < min_gap:
                adj[i] = adj[i - 1] + min_gap
        if n > 1:
            overflow = adj[-1] - (adj[0] + 2 * np.pi - min_gap)
            if overflow > 0:
                adj -= overflow * (np.arange(n) / (n - 1))

    r_txt = r_max - 0.05
    for d, th in zip(recs, adj):
        ax.plot(
            [d["theta"], th], [d["r"], r_txt],
            color="#aaaaaa", lw=0.4, zorder=8, solid_capstyle="round",
        )
        ax.text(
            th, r_txt, d["gene"], fontsize=fontsize, fontstyle="italic",
            color=d["color"], fontweight=d["fw"], ha="center", va="bottom",
            zorder=11,
        )


def plot_panel_E(
    df, ax=None, labels="default", label_fontsize=LABEL_FONTSIZE, size_scale=1.0
):
    """Draw the polar rhythmic-gene plot. Pass a polar `ax` to embed it elsewhere.

    `labels` selects the gene-label placement strategy: "default" (radial offset),
    "adjusttext", "adjusttext_cartesian", "polar" (adjust_polar_text), "ring", or
    "none". See the strategy block above for details.

    `label_fontsize` sets the size of the gene names (the panel's other text --
    ticks, legend, axis title -- is unaffected).

    `size_scale` multiplies every marker's area (data points and the R^2 size
    legend), on top of the per-category `s_scale` in `cat_style`. Default 1.0
    reproduces the original sizing exactly.
    """
    category_names, gene_to_category = assign_categories(df)

    def assign_category(row):
        if row["is_ccg"]:
            return "Clock reference"
        if row["gene"] in gene_to_category:
            return gene_to_category[row["gene"]]
        return "Other"

    df = df.copy()
    df["category"] = df.apply(assign_category, axis=1)

    cat_style = {
        "Clock reference": dict(
            color="#c44e52", s_scale=1, alpha=0.90, zorder=5, ec="white", lw=0.4
        ),
        "Other": dict(
            color="#222222", s_scale=1, alpha=0.40, zorder=1, ec="none", lw=0.0
        ),
    }
    for i, name in enumerate(category_names):
        cat_style[name] = dict(
            color=CATEGORY_COLORS[i % len(CATEGORY_COLORS)],
            s_scale=1,
            alpha=0.75,
            zorder=3,
            ec="white",
            lw=0.3,
        )
    plot_order = ["Other"] + category_names + ["Clock reference"]

    # Auto-select gene labels: all clock genes, top 5 per pathway by r2, top 10
    # unannotated by amplitude.
    ccg_df = df[df["is_ccg"]]
    label_genes = set(ccg_df["gene"])
    for cat_name in category_names:
        for _, row in df[df["category"] == cat_name].nlargest(5, "r2").iterrows():
            label_genes.add(row["gene"])
    for _, row in df[df["category"] == "Other"].nlargest(10, "log2fc").iterrows():
        label_genes.add(row["gene"])

    if ax is None:
        fig, ax = plt.subplots(
            figsize=(5.5, 5.5), subplot_kw=dict(projection="polar")
        )
    else:
        fig = ax.figure

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_facecolor("#fafafa")
    ax.spines["polar"].set_linewidth(0.6)
    ax.spines["polar"].set_color("black")
    ax.grid(True, lw=0.4, color="#bbbbbb", alpha=0.8)
    ax.tick_params(axis="both", which="major", labelsize=11, colors="black")
    ax.set_rlabel_position(45)
    # Headroom past the largest dot (Dbp/Nr1d1 at log2fc~4.05) so big markers near
    # the rim aren't clipped by the polar spine.
    R_LIM = max(4.0, float(df["log2fc"].max())) + 0.8
    ax.set_ylim(0, R_LIM)
    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels(["1", "2", "3", "4"], fontsize=10, color="black")

    ct_ticks = np.arange(0, 24, 3)
    ax.set_xticks(ct_ticks * 2 * np.pi / 24)
    ax.set_xticklabels([f"CT{int(h)}" for h in ct_ticks], fontsize=11, color="black")

    # Scatter
    for cat in plot_order:
        sub = df[df["category"] == cat]
        if sub.empty:
            continue
        st = cat_style.get(cat, cat_style["Other"])
        sizes = sub["r2"] * st["s_scale"] * size_scale * 300
        ax.scatter(
            sub["theta"],
            sub["log2fc"],
            s=sizes,
            c=st["color"],
            alpha=st["alpha"],
            zorder=st["zorder"],
            edgecolors=st["ec"],
            linewidths=st["lw"],
        )

    # Gene labels — placement strategy chosen by `labels`.
    R_MAX = R_LIM
    recs = _label_records(df, label_genes, cat_style)
    if labels == "none":
        pass
    elif labels == "default":
        _labels_default(ax, recs, R_MAX, fontsize=label_fontsize)
    elif labels == "adjusttext":
        _labels_adjusttext(ax, recs, R_MAX, fontsize=label_fontsize)
    elif labels == "adjusttext_cartesian":
        _labels_adjusttext_cartesian(ax, recs, R_MAX, fontsize=label_fontsize)
    elif labels == "polar":
        _labels_polar(ax, df, label_genes, fontsize=label_fontsize)
    elif labels == "ring":
        _labels_ring(ax, recs, R_MAX, fontsize=label_fontsize)
    else:
        raise ValueError(
            f"unknown labels={labels!r}; choose default / adjusttext / "
            "adjusttext_cartesian / polar / ring / none"
        )

    ax.text(
        np.radians(47),
        R_LIM + 0.3,
        "Amplitude (log2FC)",
        fontsize=11,
        color="black",
        ha="center",
        rotation=-45,
    )

    # Legend
    handles = []
    st = cat_style["Clock reference"]
    handles.append(
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=st["color"],
            markersize=5.5, alpha=st["alpha"], label="Clock reference",
            markeredgecolor="white", markeredgewidth=0.3,
        )
    )
    for cat_name in category_names:
        st = cat_style[cat_name]
        short = cat_name if len(cat_name) < 30 else cat_name[:28] + "…"
        handles.append(
            Line2D(
                [0], [0], marker="o", color="none", markerfacecolor=st["color"],
                markersize=4.5, alpha=st["alpha"], label=short,
                markeredgecolor="white", markeredgewidth=0.3,
            )
        )
    st = cat_style["Other"]
    handles.append(
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=st["color"],
            markersize=3.5, alpha=st["alpha"], label="Other",
            markeredgecolor="none", markeredgewidth=0,
        )
    )
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.62, -0.15),
        ncol=min(3, len(handles)),
        frameon=False,
        fontsize=10,
        handletextpad=0.3,
        columnspacing=1.0,
    )

    # R^2 size legend (inset, bottom-right). Use ax-relative inset_axes (not
    # fig.add_axes) so it stays inside the panel when embedded in a mosaic.
    r2_vals = [0.25, 0.50, 0.75, 1.00]
    ref_scale = cat_style["Other"]["s_scale"]
    ax_sz = ax.inset_axes([-0.14, -0.06, 0.42, 0.14])
    ax_sz.set_aspect("equal")
    ax_sz.axis("off")
    for x, r2 in zip([0, 1, 2, 3], r2_vals):
        ax_sz.scatter(
            x, 0.3, s=r2 * ref_scale * size_scale * 300, color="#888888", alpha=0.6,
            edgecolors="white", linewidths=0.3, zorder=3,
        )
        ax_sz.text(x, -0.3, f"{r2:.2f}", ha="center", va="top", fontsize=10, color="black")
    ax_sz.text(1.5, 0.95, "R²", ha="center", va="bottom", fontsize=11, color="black")
    ax_sz.set_xlim(-0.8, 3.8)
    ax_sz.set_ylim(-0.5, 1.1)

    return fig, ax


LABEL_METHODS = ["default", "adjusttext", "adjusttext_cartesian", "polar", "ring"]


def main(label_methods=None):
    """Render the panel once per label-placement method so they can be compared.

    Pass e.g. main(["default"]) to render a single method. The default method is
    additionally saved under the plain name FIGURE_CELLS_panelE.
    """
    from scritmo.plot.panels_plot_helpers import save_files

    methods = label_methods or LABEL_METHODS
    df = load_rgenes()
    out = REPO + "plot/FIGURES/"
    for m in methods:
        fig, _ = plot_panel_E(df, labels=m)
        fig.tight_layout()
        save_files(fig, f"FIGURE_CELLS_panelE_labels-{m}", path=out)
        if m == "default":
            save_files(fig, "FIGURE_CELLS_panelE", path=out)
        plt.close(fig)
        print(f"  saved labels={m}")
    print(f"\n SUCCESS -> {out}FIGURE_CELLS_panelE_labels-*.{{pdf,svg}} \n")


if __name__ == "__main__":
    import sys

    args = [a for a in sys.argv[1:] if a in LABEL_METHODS]
    main(args or None)
