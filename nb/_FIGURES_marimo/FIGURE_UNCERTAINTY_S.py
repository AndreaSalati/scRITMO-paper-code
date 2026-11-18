import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Single-cell-level presentation diagnostics — reviewer point #5

    Plots for **R2-5** and **R2-6** on the mammal datasets (Clock-Reference =
    `ccg`, Extended-Set = `big`). Per-cell quantities come straight from the
    existing inference results (`results/separate/{ccg,big}_run.csv`), tidied by
    `experiments/review/run_sc_diagnostics.py` into `results/review/sc_percell.csv` +
    `results/sc_diag_stats.csv`.

    - **R2-5** — instead of binarizing the posterior width σ_u into low/high
      (Fig S3C), show the **full per-cell AE-vs-σ_u scatter** and quantify it
      (Pearson R², Spearman ρ). σ_u is a graded, monotone predictor of error.
    - **R2-6** — instead of AE boxplots (Fig 2F/3H), show the **full
      predicted-vs-true phase scatter** per context. True phase is only sampled
      at 4–6 discrete ZT, so we annotate the median AE and the **mean resultant
      length R** of the error (R=1 perfectly phase-locked, R=0 uniform) — robust
      where the Jammalamadaka circular correlation is degenerate on a balanced
      ZT grid.
    """)
    return


@app.cell
def _():
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import marimo as mo

    RH = 24.0 / (2 * np.pi)  # radians -> hours

    import sys as _sys
    _HERE = os.path.dirname(os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO  # nb/_FIGURES_marimo/paths.py (repo root, trailing slash)

    RESULTS = REPO + "results/review/"  # outputs of experiments/review/run_sc_diagnostics.py
    SEPARATE = REPO + "results/separate/"
    FIGS = REPO + "plot/review_diagnostics/"  # exploratory png panels, not in the paper
    os.makedirs(FIGS, exist_ok=True)

    SET_ORDER = ["Clock-Reference", "Extended-Set"]
    SET_COLOR = {"Clock-Reference": "#377eb8", "Extended-Set": "#e41a1c"}

    # cell types kept in the paper figures: structural/parenchymal cells + the single
    # Lyve+ macrophage population. Drops AORTA_Endothelial and every other immune cell
    # (AORTA_Macrophage, SKIN_Dendritic, SKIN_Earl2+/Ly6c2+ macrophages).
    GOOD_CT = ["AORTA_Fibroblast", "AORTA_Smc", "LIVER_Hepatocyte",
               "SKIN_Fibroblast", "SKIN_Lyve+_Macrophage"]

    def nice_ct(c):
        organ, *rest = c.split("_")
        return f"{organ.capitalize()} {' '.join(rest)}".replace("Lyve+", "Lyve1+")

    return (
        FIGS,
        GOOD_CT,
        RESULTS,
        RH,
        SEPARATE,
        SET_COLOR,
        SET_ORDER,
        mo,
        nice_ct,
        np,
        os,
        pd,
        plt,
    )


@app.cell
def _(GOOD_CT, RESULTS, RH, os, pd):
    pc = pd.read_csv(os.path.join(RESULTS, "sc_percell.csv"))
    # sc_percell.csv stores the posterior cSTD in RADIANS under the name sigma_u_h
    # (run_sc_diagnostics.py renames post_std_c without converting). Convert to hours
    # here so the axes labelled "(h)" are right. Spearman rho is unaffected.
    for _c in ("sigma_u_h", "sigma_u_centered_h"):
        if _c in pc.columns:
            pc[_c] = pc[_c] * RH
    stats = pd.read_csv(os.path.join(RESULTS, "sc_diag_stats.csv"))
    zt_stats = pd.read_csv(os.path.join(RESULTS, "sc_zt_stats.csv"))
    # keep only the paper cell types (drops AORTA_Endothelial + immune except Lyve+)
    pc = pc[pc["context"].isin(GOOD_CT)].copy()
    stats = stats[stats["context"].isin(GOOD_CT + ["__POOLED__"])].copy()
    pc.head()
    return pc, stats


@app.cell(hide_code=True)
def _(mo, stats):
    mo.md("### Summary stats (per context + pooled)")
    _cols = ["set_label", "context", "n_cells", "n_ZT", "R2_AE_sigma",
             "spearman_rho_AE_sigma", "median_AE_h", "circ_r2_identity"]
    mo.ui.table(stats[_cols].round(3), selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## R2-5 — per-cell absolute error vs posterior width σ_u
    """)
    return


@app.cell
def _(FIGS, SET_ORDER, np, os, pc, plt, stats):
    def _r25(pc, stats):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=False, sharey=True)
        for ax, st in zip(axes, SET_ORDER):
            d = pc[pc["set_label"] == st]
            x, y = d["sigma_u_h"].values, d["AE_h"].values
            hb = ax.hexbin(x, y, gridsize=40, bins="log", cmap="viridis", mincnt=1)
            # binned median trend (decile bins of sigma_u)
            _edges = np.quantile(x, np.linspace(0, 1, 11))
            _edges = np.unique(_edges)
            _mid = 0.5 * (_edges[:-1] + _edges[1:])
            _idx = np.digitize(x, _edges[1:-1])
            _med = [np.median(y[_idx == k]) for k in range(len(_mid))]
            ax.plot(_mid, _med, "-o", color="white", mec="black", ms=5, lw=2,
                    label="binned median AE")
            row = stats[(stats.set_label == st) & (stats.context == "__POOLED__")].iloc[0]
            ax.set_title(f"{st}\nR²={row.R2_AE_sigma:.2f}  ρ={row.spearman_rho_AE_sigma:.2f}  "
                         f"(n={int(row.n_cells)})", fontsize=11)
            ax.set_xlabel("posterior width  σ_u  (h)")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("per-cell absolute error  AE  (h)")
        fig.colorbar(hb, ax=axes, label="cells (log)", fraction=0.04, pad=0.02)
        fig.suptitle("σ_u is a graded predictor of phase error (replaces low/high binning, Fig S3C)",
                     fontsize=12, y=1.02)
        fig.savefig(os.path.join(FIGS, "R2-5_AE_vs_sigma_u.png"),
                    dpi=200, bbox_inches="tight")
        return fig

    fig_r25 = _r25(pc, stats)
    fig_r25
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Per-context view of the same relationship (ρ varies by cell type — another
    reason a single low/high split is lossy).

    **Trend = single OLS linear fit** of AE on σ_u (one straight line per panel),
    replacing the earlier quantile-binned running median + IQR band. The **ρ printed in
    each panel is the Spearman rank correlation computed over ALL cells** by
    `run_sc_diagnostics.py` — it is independent of this line. σ_u is strongly
    right-skewed (Extended-Set skew ≈ 3.8: most cells at 0.2–0.4 h, long tail), so the
    largest-σ_u **outliers are clipped from the display** via `clip_q` (default 0.99 →
    drop the top 1% σ_u per panel); only the scatter + fit are affected, the printed ρ
    statistics are not. A **log-σ_u** variant is emitted too (log of a circular SD has
    no clean meaning, but it de-crowds the display).
    """)
    return


@app.cell
def _(np):
    def quantile_trend(x, y, nbins=10):
        """Equal-COUNT (quantile) bins. Returns per-bin median σ_u, median AE, and
        IQR (q25, q75) of AE — robust where the variable is heavily skewed."""
        x = np.asarray(x); y = np.asarray(y)
        qs = np.quantile(x, np.linspace(0, 1, nbins + 1))
        qs[-1] += 1e-9
        idx = np.clip(np.digitize(x, qs[1:-1]), 0, nbins - 1)
        xm, ym, lo, hi = [], [], [], []
        for k in range(nbins):
            yk = y[idx == k]
            if len(yk) < 5:
                continue
            xm.append(np.median(x[idx == k])); ym.append(np.median(yk))
            lo.append(np.percentile(yk, 25)); hi.append(np.percentile(yk, 75))
        return map(np.array, (xm, ym, lo, hi))

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## panel A
    """)
    return


@app.cell
def _():
    clip_q = 0.98
    return (clip_q,)


@app.cell
def _(FIGS, SET_COLOR, clip_q, nice_ct, np, os, pc, plt, stats):
    def r25_ct(pc, stats, logx=False, clip_q=clip_q):
        cts = sorted(pc["context"].unique())
        fig, axes = plt.subplots(2, len(cts), figsize=(3.0 * len(cts), 6.2),
                                 sharex="col", sharey=True)
        for j, ct in enumerate(cts):
            for i, st in enumerate(["Clock-Reference", "Extended-Set"]):
                ax = axes[i, j]
                d = pc[(pc.context == ct) & (pc.set_label == st)]
                x, y = d["sigma_u_h"].values, d["AE_h"].values
                # clip the largest-sigma_u outliers from the DISPLAY only; the ρ in
                # the label comes from run_sc_diagnostics.py over ALL cells.
                if clip_q < 1.0 and len(x):
                    keep = x <= np.quantile(x, clip_q)
                    x, y = x[keep], y[keep]
                ax.scatter(x, y, s=3, alpha=0.06, color=SET_COLOR[st], rasterized=True)
                # single straight OLS fit line (AE on sigma_u)
                if len(x) > 1:
                    slope, icpt = np.polyfit(x, y, 1)
                    xs = np.linspace(x.min(), x.max(), 100)
                    ax.plot(xs, icpt + slope * xs, "-", color="black", lw=1.8)
                if logx:
                    ax.set_xscale("log")
                row = stats[(stats.set_label == st) & (stats.context == ct)].iloc[0]
                ax.text(0.04, 0.95, f"ρ={row.spearman_rho_AE_sigma:.2f}",
                        transform=ax.transAxes, va="top", fontsize=8)
                ax.spines[["top", "right"]].set_visible(False)
                if i == 0:
                    ax.set_title(nice_ct(ct), fontsize=9)
                if j == 0:
                    ax.set_ylabel(f"{st}\nAE (h)", fontsize=9)
                if i == 1:
                    ax.set_xlabel("σ_u (h, log)" if logx else "σ_u (h)", fontsize=8)
        fig.suptitle("AE vs σ_u per cell type — OLS linear fit (line)"
                     + ("  [log σ_u]" if logx else ""), fontsize=11, y=1.01)
        fig.tight_layout()
        _tag = "_logx" if logx else ""
        fig.savefig(os.path.join(FIGS, f"R2-5_AE_vs_sigma_u_by_context{_tag}.png"),
                    dpi=200, bbox_inches="tight")
        return fig

    fig_r25_ct = r25_ct(pc, stats, logx=False, clip_q=0.99)
    fig_r25_ct
    return


@app.cell
def _():
    # fig_r25_ct_log = r25_ct(pc, stats, logx=True, clip_q=clip_q)
    # fig_r25_ct_log
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## R2-5 (control) — is the AE–σ_u link confounded by circadian phase? (No.)

    σ_u changes systematically across the cycle (Fig S1B), so the paper's low/high
    split (Fig 1G, S3C) is taken **within each (cell type, timepoint)** group, not on
    pooled σ_u (`groupby(["context","ext_time_hours"])` — a detail not yet stated in
    the manuscript; add a Methods sentence).

    **Conclusion: the ZT confound is weak.** Comparing pooled ρ to the **median of the
    per-ZT ρ** (the trustworthy summary), they agree to ≲0.05 in every cell type, and
    pooled is sometimes higher (Extended-Set liver: pooled 0.35 vs per-ZT median 0.26).
    Controlling for collection time does not materially change the correlation, so we
    do **not** lean on this as a rebuttal headline.

    Metric = **Spearman ρ** (monotone, robust to the heavy AE tail; Pearson r in
    `sc_zt_stats.csv`).

    **Plot 1** — pooled ρ (red ◆) vs the per-ZT ρ distribution (grey ●, box). Per-ZT
    values scatter around the pooled value, mostly positive but noisy (at a single ZT
    the easy/hard-phase-region effect can flip the sign). ⚠️ The gold ★ (within-ZT
    *partial* ρ) is **inflated** by rank-pooling across groups — trust the box median,
    not the star.

    **Plot 2** — hepatocytes, both gene sets, log σ_u (per-ZT trends + within-ZT
    centering). Kept for completeness; the effect is small per the conclusion above.
    """)
    return


@app.cell
def _():
    # def _r25_perzt_rho(zt_stats, stats):
    #     sets = ["Clock-Reference", "Extended-Set"]
    #     cts = sorted(zt_stats["context"].unique())
    #     xpos = {c: i for i, c in enumerate(cts)}
    #     fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    #     for ax, st in zip(axes, sets):
    #         z = zt_stats[zt_stats.set_label == st]
    #         for c in cts:
    #             gz = z[z.context == c]
    #             _x = np.full(len(gz), xpos[c]) + (np.arange(len(gz)) % 7 - 3) * 0.035
    #             ax.scatter(_x, gz["spearman_rho"], s=28, color=SET_COLOR[st],
    #                        alpha=0.8, zorder=3, edgecolor="white", linewidth=0.4)
    #             ax.boxplot(gz["spearman_rho"], positions=[xpos[c]], widths=0.55,
    #                        showfliers=False, medianprops=dict(color="black"))
    #             # pooled rho (diamond) + within-ZT partial rho (star)
    #             row = stats[(stats.set_label == st) & (stats.context == c)].iloc[0]
    #             ax.scatter([xpos[c]], [row.spearman_rho_AE_sigma], marker="D", s=70,
    #                        color="crimson", zorder=5, label="_pooled")
    #             ax.scatter([xpos[c]], [row.spearman_rho_within_ZT], marker="*", s=160,
    #                        color="gold", edgecolor="black", linewidth=0.5, zorder=6,
    #                        label="_within")
    #         ax.axhline(0, ls=":", color="grey", lw=1)
    #         ax.set_xticks(range(len(cts)))
    #         ax.set_xticklabels([nice_ct(c) for c in cts], rotation=30, ha="right", fontsize=8)
    #         ax.set_title(st, fontsize=11)
    #         ax.set_ylabel("Spearman ρ  (AE vs σ_u)")
    #         ax.spines[["top", "right"]].set_visible(False)
    #     # one shared legend
    #     from matplotlib.lines import Line2D
    #     handles = [
    #         Line2D([0], [0], marker="o", ls="", color="grey", label="per-ZT ρ (one per timepoint)"),
    #         Line2D([0], [0], marker="D", ls="", color="crimson", label="pooled ρ (ignores ZT)"),
    #         Line2D([0], [0], marker="*", ls="", color="gold", mec="black", label="within-ZT partial ρ"),
    #     ]
    #     axes[1].legend(handles=handles, frameon=False, fontsize=8, loc="upper right")
    #     fig.suptitle("Per-timepoint vs pooled AE–σ_u correlation: per-ZT ρ mostly positive, "
    #                  "scattered around the pooled value", fontsize=12, y=1.02)
    #     fig.tight_layout()
    #     fig.savefig(os.path.join(FIGS, "R2-5_perZT_rho.png"), dpi=200, bbox_inches="tight")
    #     return fig

    # fig_perzt = _r25_perzt_rho(zt_stats, stats)
    # fig_perzt
    return


@app.cell
def _():
    # def _r25_zt(pc, stats, ct="LIVER_Hepatocyte"):
    #     from scipy.stats import binned_statistic
    #     sets = ["Clock-Reference", "Extended-Set"]
    #     fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex="col")
    #     for r, st in enumerate(sets):
    #         d = pc[(pc.context == ct) & (pc.set_label == st)].copy()
    #         zts = sorted(d["ZT"].unique())
    #         cmap = plt.cm.viridis(np.linspace(0, 0.92, len(zts)))
    #         row = stats[(stats.set_label == st) & (stats.context == ct)].iloc[0]
    #         axA, axB = axes[r, 0], axes[r, 1]

    #         # Panel A: per-ZT trends, LOG sigma_u axis
    #         for c, zt in zip(cmap, zts):
    #             g = d[d.ZT == zt]
    #             axA.scatter(g["sigma_u_h"], g["AE_h"], s=4, alpha=0.10, color=c,
    #                         rasterized=True)
    #             _lx = np.log10(g["sigma_u_h"].values)
    #             _m, _e, _ = binned_statistic(_lx, g["AE_h"].values,
    #                                          statistic="median", bins=6)
    #             _mid = 10 ** (0.5 * (_e[:-1] + _e[1:]))
    #             axA.plot(_mid, _m, "-", color=c, lw=2, label=f"ZT{zt}")
    #         axA.set_xscale("log")
    #         axA.set_title(f"{st} — per-timepoint trends\npooled ρ = {row.spearman_rho_AE_sigma:.2f}",
    #                       fontsize=10)
    #         axA.set_ylabel("absolute error  AE  (h)")
    #         axA.legend(frameon=False, fontsize=7, title="true ZT", ncol=2)
    #         axA.spines[["top", "right"]].set_visible(False)
    #         if r == 1:
    #             axA.set_xlabel("posterior width  σ_u  (h, log scale)")

    #         # Panel B: within-ZT-centered sigma_u (linear; can be negative)
    #         x = d["sigma_u_centered_h"].values
    #         y = d["AE_h"].values
    #         axB.scatter(x, y, s=4, alpha=0.08, color="#555555", rasterized=True)
    #         _m, _e, _ = binned_statistic(x, y, statistic="median", bins=10)
    #         _mid = 0.5 * (_e[:-1] + _e[1:])
    #         axB.plot(_mid, _m, "-o", color="crimson", ms=4, lw=2, label="binned median AE")
    #         axB.axvline(0, ls=":", color="grey", lw=1)
    #         axB.set_title(f"{st} — within-ZT centered\nwithin-ZT ρ = {row.spearman_rho_within_ZT:.2f}",
    #                       fontsize=10)
    #         axB.legend(frameon=False, fontsize=8)
    #         axB.spines[["top", "right"]].set_visible(False)
    #         if r == 1:
    #             axB.set_xlabel("σ_u − median(σ_u | ZT)   (h)")

    #     fig.suptitle(f"{ct.replace('_', ' ')}: σ_u predicts error within each timepoint "
    #                  "(both gene sets)", fontsize=12, y=1.0)
    #     fig.tight_layout()
    #     fig.savefig(os.path.join(FIGS, "R2-5_AE_vs_sigma_u_within_ZT.png"),
    #                 dpi=200, bbox_inches="tight")
    #     return fig

    # fig_r25_zt = _r25_zt(pc, stats)
    # fig_r25_zt
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## R2-6 — predicted vs true phase scatter (per context)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # panel B
    """)
    return


@app.cell
def _(FIGS, RH, SET_COLOR, nice_ct, np, os, pc, plt, stats):
    def r26(pc, stats, st):
        cts = sorted(pc["context"].unique())
        fig, axes = plt.subplots(1, len(cts), figsize=(2.9 * len(cts), 3.1),
                                 sharex=True, sharey=True)
        rng_seed = 0
        for ax, ct in zip(axes, cts):
            d = pc[(pc.context == ct) & (pc.set_label == st)]
            true_h = (d["true_phase"].values * RH) % 24
            pred_h = (d["pred_aligned"].values * RH) % 24
            # deterministic jitter on the discrete true ZT for visibility
            jit = ((np.arange(len(true_h)) % 97) / 97.0 - 0.5) * 1.1
            ax.scatter(true_h + jit, pred_h, s=3, alpha=0.12,
                       color=SET_COLOR[st], rasterized=True)
            ax.plot([0, 24], [0, 24], ls=":", color="grey", lw=1)
            row = stats[(stats.set_label == st) & (stats.context == ct)].iloc[0]
            ax.set_title(f"{nice_ct(ct)}\nAE={row.median_AE_h:.1f}h  "
                         f"R²={row.circ_r2_identity:.2f}",
                         fontsize=8.5)
            ax.set_xticks([0, 6, 12, 18, 24])
            ax.set_yticks([0, 6, 12, 18, 24])
            ax.set_xlabel("true ZT (h)", fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("predicted phase (h)", fontsize=9)
        fig.suptitle(f"{st}: predicted vs true phase (replaces AE boxplots, Fig 2F/3H)",
                     fontsize=11, y=1.05)
        fig.tight_layout()
        _tag = "ccg" if st == "Clock-Reference" else "big"
        fig.savefig(os.path.join(FIGS, f"R2-6_pred_vs_true_{_tag}.png"),
                    dpi=200, bbox_inches="tight")
        return fig

    fig_r26_ccg = r26(pc, stats, "Clock-Reference")
    fig_r26_ccg
    return (r26,)


@app.cell
def _(pc, r26, stats):
    fig_r26_big = r26(pc, stats, "Extended-Set")
    fig_r26_big
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Reading the panels.** Points cluster along the diagonal where phase is
    recovered; the spread *off* the diagonal is the per-cell error the boxplots
    hide. Extended-Set tightens every context (higher R, lower AE) except
    `SKIN Lyve+ Macrophage`, which stays diffuse (R≈0.36, AE≈3.4h) — the same
    cell type flagged as poorly-resolved / near-arrhythmic in the manuscript.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Assembled review (supplementary) figure

    The two non-commented diagnostics composed into a single figure (saved as PNG +
    PDF in `plot/FIGURES/`). The painters re-use the exact plotting
    logic of the exploratory cells; the assembly mirrors
    `figure_flash_phig_nulls.py` (ax-accepting panel painters + a gridspec, multi-axes
    panels drawn into sub-gridspecs).

    - **A** — per-cell-type AE vs posterior width σ_u (2 rows: Clock-Reference /
      Extended-Set × contexts), OLS fit per panel, σ_u clipped at `clip_q` for display.
    - **B** — predicted vs true phase, **fused** into the same 2-row grid (the two
      separate `r26` row-figures above, now one panel matching A's layout).
    """)
    return


@app.cell
def _(RH, SET_COLOR, nice_ct, np):
    # ------- panel painters (each draws into a supplied sub-gridspec) -------
    # Plain parameter / local names only; marimo mangles `_`-prefixed names, so any
    # underscore local inside a cell-defined function would read as an unset global
    # (see the repo marimo-underscore gotcha). Closure globals (np, RH, ...) are fine.
    def panel_sigma_grid(fig, subspec, pc, stats, su_table, clip_q=0.99):
        """Panel A — per-cell AE vs σ_u, 2 rows (Clock-Reference / Extended-Set) x
        contexts, single OLS fit per panel; σ_u outliers clipped for display only
        (the ρ label is the full-data Spearman). Returns the top-left axis."""
        cts = sorted(pc["context"].unique())
        sets = ["Clock-Reference", "Extended-Set"]
        sub_gs = subspec.subgridspec(len(sets), len(cts), wspace=0.12, hspace=0.45)
        grid = [[None] * len(cts) for ri in range(len(sets))]
        first = None
        for i, st in enumerate(sets):
            for j, ct in enumerate(cts):
                ax = fig.add_subplot(sub_gs[i, j], sharex=grid[0][j], sharey=first)
                grid[i][j] = ax
                if first is None:
                    first = ax
                d = pc[(pc.context == ct) & (pc.set_label == st)]
                x, y = d["sigma_u_h"].values, d["AE_h"].values
                if clip_q < 1.0 and len(x):
                    keep = x <= np.quantile(x, clip_q)
                    x, y = x[keep], y[keep]
                ax.scatter(x, y, s=3, alpha=0.06, color=SET_COLOR[st], rasterized=True)
                if len(x) > 1:
                    slope, icpt = np.polyfit(x, y, 1)
                    xs = np.linspace(x.min(), x.max(), 100)
                    ax.plot(xs, icpt + slope * xs, "-", color="black", lw=1.8)
                srow = su_table[(su_table.set_label == st) & (su_table.context == ct)].iloc[0]
                ax.text(0.04, 0.95, f"ρ = {srow.rho:.2f}\n[{srow.rho_lo:.2f}, {srow.rho_hi:.2f}]",
                        transform=ax.transAxes, va="top", fontsize=7.5)
                ax.spines[["top", "right"]].set_visible(False)
                if i == 0:
                    ax.set_title(nice_ct(ct), fontsize=9)
                if j == 0:
                    ax.set_ylabel(f"{st}\nAE (h)", fontsize=9)
                if i == len(sets) - 1:
                    ax.set_xlabel("σ_u (h)", fontsize=8)
        return first

    def panel_pred_true_grid(fig, subspec, pc, stats):
        """Panel B — predicted vs true phase, FUSED into the same 2-row x contexts
        grid as panel A (top: Clock-Reference, bottom: Extended-Set). Per-panel
        median AE and circular R² about the identity line annotated. Returns the
        top-left axis."""
        cts = sorted(pc["context"].unique())
        sets = ["Clock-Reference", "Extended-Set"]
        sub_gs = subspec.subgridspec(len(sets), len(cts), wspace=0.12, hspace=0.45)
        first = None
        for i, st in enumerate(sets):
            for j, ct in enumerate(cts):
                ax = fig.add_subplot(sub_gs[i, j], sharex=first, sharey=first)
                if first is None:
                    first = ax
                d = pc[(pc.context == ct) & (pc.set_label == st)]
                true_h = (d["true_phase"].values * RH) % 24
                pred_h = (d["pred_aligned"].values * RH) % 24
                jit = ((np.arange(len(true_h)) % 97) / 97.0 - 0.5) * 1.1
                ax.scatter(true_h + jit, pred_h, s=3, alpha=0.12,
                           color=SET_COLOR[st], rasterized=True)
                ax.plot([0, 24], [0, 24], ls=":", color="grey", lw=1)
                row = stats[(stats.set_label == st) & (stats.context == ct)].iloc[0]
                ax.text(0.96, 0.95,
                        f"AE={row.median_AE_h:.1f}h\nR²={row.circ_r2_identity:.2f}",
                        transform=ax.transAxes, va="top", ha="right", fontsize=7)
                ax.set_xticks([0, 6, 12, 18, 24])
                ax.set_yticks([0, 6, 12, 18, 24])
                ax.spines[["top", "right"]].set_visible(False)
                if i == 0:
                    ax.set_title(nice_ct(ct), fontsize=9)
                if j == 0:
                    ax.set_ylabel(f"{st}\npred. phase (h)", fontsize=9)
                if i == len(sets) - 1:
                    ax.set_xlabel("true ZT (h)", fontsize=8)
        return first

    return panel_pred_true_grid, panel_sigma_grid


@app.cell
def _(clip_q, panel_pred_true_grid, panel_sigma_grid, pc, plt, stats, su_table):
    _nct = pc["context"].nunique()
    fig_uncert = plt.figure(figsize=(3.0 * _nct, 12.5))
    _outer = fig_uncert.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.32)

    _axA = panel_sigma_grid(fig_uncert, _outer[0, 0], pc, stats, su_table, clip_q=clip_q)
    _axB = panel_pred_true_grid(fig_uncert, _outer[1, 0], pc, stats)

    for _lab, _ax in {"A": _axA, "B": _axB}.items():
        if _ax is not None:
            _ax.text(-0.09, 1.16, _lab, transform=_ax.transAxes, fontsize=18,
                     fontweight="bold", va="bottom", ha="right")
    fig_uncert
    return (fig_uncert,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Figure caption

    **Supplementary figure — σ_u is a graded predictor of phase error, and the full
    predicted-vs-true scatter (Reviewer points R2-5 / R2-6).** Per-cell quantities from
    the mammal inference results (`results/separate/{ccg,big}_run.csv`), tidied by
    `run_sc_diagnostics.py`. Rows in both panels: Clock-Reference (top) and Extended-Set
    (bottom); columns are cell types.

    **(A)** Per-cell absolute error (AE) vs posterior width σ_u, with a single OLS linear
    fit per panel. The printed ρ is the Spearman rank correlation over **all** cells
    (computed in `run_sc_diagnostics.py`); the largest-σ_u outliers are clipped from the
    display only (`clip_q`), so the fit and ρ stat are unaffected. σ_u is a graded,
    monotone predictor of error — it replaces the low/high σ_u binning of Fig S3C.

    **(B)** Predicted vs true phase per cell type (grey dotted = identity; the discrete
    true ZT is jittered for visibility). Annotated with the median AE and the circular R²
    about the identity line — a coefficient of determination whose residuals are wrapped
    angular distances, so it respects the topology of the circle (R²=1 perfect, can be
    negative; measures fit to the y=x diagonal the panel draws). Off-diagonal spread is the
    per-cell error the AE boxplots (Fig 2F/3H) hide; Extended-Set tightens every context
    except `SKIN Lyve+ Macrophage` (near-arrhythmic in the manuscript).
    """)
    return


@app.cell
def _(RESULTS, fig_uncert, mo, os):
    # Supplementary Figure S7 -> plot/FIGURES/S_FIGURE_UNCERTAINTY.{png,pdf}
    _outdir = os.path.join(RESULTS, "..", "..", "plot", "FIGURES")
    os.makedirs(_outdir, exist_ok=True)
    _png = os.path.join(_outdir, "S_FIGURE_UNCERTAINTY.png")
    _pdf = os.path.join(_outdir, "S_FIGURE_UNCERTAINTY.pdf")
    fig_uncert.savefig(_png, dpi=200, bbox_inches="tight")
    fig_uncert.savefig(_pdf, bbox_inches="tight")
    mo.md(f"Saved → `{os.path.normpath(_png)}`  and  `.pdf`")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Correlation of σ_u with phase error: statistics (reviewer R2.6)

    The reviewer asks whether the σ_u / error correlations (ρ = 0.08 to 0.35) pass a
    statistical test. Per (gene set, cell type) panel of the figure above we report:

    - **ρ**, the Spearman correlation of σ_u with the absolute error AE over all cells, and
      its two sided **p value** (`scipy.stats.spearmanr`). The p value treats cells as
      independent. They are not (cells of one animal share a sample), and with thousands of
      cells it is tiny even for a weak ρ, so it only says that ρ differs from 0.
    - a **95% cluster bootstrap interval** for ρ. A cluster is one sample (animal at one
      time point). Whole samples are resampled with replacement, so cells of one sample
      stay together. Aorta has one animal per time point, hence only 4 clusters and a
      wide, crude interval (`n_samples` is in the table).
    - **ρ² = share of rank variance** in AE that σ_u accounts for.
    - the **within sample ρ** (median, min, max over samples with at least 30 cells), which
      removes differences between animals and between time points.
    - the **effect in hours**: median AE of cells above minus below the median σ_u, with the
      split taken within each (cell type, time point) as in Fig S3C, its bootstrap interval,
      and the Mann-Whitney p value used in Fig S3C.

    Per cell results come from `results/separate/{ccg,big}_soft_nokillamps_run.csv`
    (same rows, same order as `sc_percell.csv`; the sample name is only in the first file).
    """)
    return


@app.cell
def _(GOOD_CT, RESULTS, SEPARATE, np, os, pd):
    su_suffix = "_soft_nokillamps"  # run behind sc_percell.csv (see run_sc_diagnostics.py)
    su_raw = pd.read_csv(os.path.join(RESULTS, "sc_percell.csv"))
    su_parts = []
    for su_st in ["ccg", "big"]:
        su_run = pd.read_csv(os.path.join(SEPARATE, f"{su_st}{su_suffix}_run.csv"), index_col=0)
        su_sub = su_raw[su_raw["set_type"] == su_st].copy()
        assert len(su_sub) == len(su_run) and np.allclose(
            su_sub["AE_h"].values, su_run["MAE"].values
        ), f"sc_percell.csv and {su_st}{su_suffix}_run.csv are not row aligned"
        su_sub["sample_name"] = su_run["sample_name"].astype(str).values
        su_parts.append(su_sub)
    su_cells = pd.concat(su_parts, ignore_index=True)
    su_cells = su_cells[su_cells["context"].isin(GOOD_CT)].copy()
    # one cluster = one animal sample (a sample is collected at a single time point)
    su_cells["unit"] = su_cells["ext_time_hours"].astype(str) + "_" + su_cells["sample_name"]
    # high / low sigma_u: split at the median within each (set, cell type, time point)
    su_med = su_cells.groupby(["set_label", "context", "ext_time_hours"])["sigma_u_h"].transform("median")
    su_cells["hi"] = su_cells["sigma_u_h"] > su_med
    return (su_cells,)


@app.cell
def _(np, su_cells):
    from scipy.stats import mannwhitneyu, rankdata, spearmanr

    SU_B = 2000  # bootstrap resamples
    SU_MIN_UNIT = 30  # min cells for a within sample rho

    def fast_rho(x, y):
        return np.corrcoef(rankdata(x), rankdata(y))[0, 1]

    def su_panel(d, rng):
        x = d["sigma_u_h"].values
        y = d["AE_h"].values
        hi = d["hi"].values
        rho, p = spearmanr(x, y)
        units, inv = np.unique(d["unit"].values, return_inverse=True)
        members = [np.where(inv == k)[0] for k in range(len(units))]
        # within sample rho
        unit_rho = [spearmanr(x[m], y[m])[0] for m in members if len(m) >= SU_MIN_UNIT]
        # effect in hours: median AE (high sigma_u) minus median AE (low sigma_u)
        d_ae = np.median(y[hi]) - np.median(y[~hi])
        p_mw = mannwhitneyu(y[hi], y[~hi], alternative="two-sided").pvalue
        # cluster bootstrap: resample whole samples
        b_rho = np.empty(SU_B)
        b_dae = np.empty(SU_B)
        for b in range(SU_B):
            pick = rng.integers(0, len(units), len(units))
            sel = np.concatenate([members[k] for k in pick])
            b_rho[b] = fast_rho(x[sel], y[sel])
            hs = hi[sel]
            b_dae[b] = np.median(y[sel][hs]) - np.median(y[sel][~hs])
        return {
            "n_cells": len(d),
            "n_ZT": d["ext_time_hours"].nunique(),
            "n_samples": len(units),
            "rho": rho,
            "rho_lo": np.percentile(b_rho, 2.5),
            "rho_hi": np.percentile(b_rho, 97.5),
            "p_spearman": p,
            "rho_sq": rho**2,
            "rho_sample_median": np.median(unit_rho),
            "rho_sample_min": np.min(unit_rho),
            "rho_sample_max": np.max(unit_rho),
            "n_samples_used": len(unit_rho),
            "dAE_h": d_ae,
            "dAE_lo": np.percentile(b_dae, 2.5),
            "dAE_hi": np.percentile(b_dae, 97.5),
            "p_mannwhitney": p_mw,
        }

    return (su_panel,)


@app.cell
def _(RESULTS, np, os, pd, su_cells, su_panel):
    su_rng = np.random.default_rng(20261005)
    su_rows = []
    for (su_set, su_ct), su_d in su_cells.groupby(["set_label", "context"]):
        su_rows.append({"set_label": su_set, "context": su_ct, **su_panel(su_d, su_rng)})
    su_table = pd.DataFrame(su_rows)
    su_table.to_csv(os.path.join(RESULTS, "sigma_u_stats.csv"), index=False)
    su_table
    return (su_table,)


@app.cell
def _(mo, su_table):
    su_show = su_table.copy()
    su_show["rho [95% CI]"] = su_show.apply(
        lambda r: f"{r.rho:.2f} [{r.rho_lo:.2f}, {r.rho_hi:.2f}]", axis=1
    )
    su_show["within sample rho"] = su_show.apply(
        lambda r: f"{r.rho_sample_median:.2f} ({r.rho_sample_min:.2f} to {r.rho_sample_max:.2f})", axis=1
    )
    su_show["dAE (h) [95% CI]"] = su_show.apply(
        lambda r: f"{r.dAE_h:.2f} [{r.dAE_lo:.2f}, {r.dAE_hi:.2f}]", axis=1
    )
    su_show["p Spearman"] = su_show["p_spearman"].map(lambda v: f"{v:.1e}")
    su_show["p MW"] = su_show["p_mannwhitney"].map(lambda v: f"{v:.1e}")
    su_show["rho^2"] = su_show["rho_sq"].round(3)
    mo.vstack([
        mo.md("### σ_u vs AE, per panel (also saved to `results/review/sigma_u_stats.csv`)"),
        mo.ui.table(
            su_show[["set_label", "context", "n_cells", "n_ZT", "n_samples", "rho [95% CI]",
                     "p Spearman", "rho^2", "within sample rho", "dAE (h) [95% CI]", "p MW"]],
            selection=None,
        ),
        mo.md(
            f"Range of ρ: {su_table.rho.min():.2f} to {su_table.rho.max():.2f}. "
            f"Largest Spearman p: {su_table.p_spearman.max():.1e}. "
            f"Largest ρ²: {su_table.rho_sq.max():.2f}. "
            f"Panels whose bootstrap interval excludes 0: "
            f"{int(((su_table.rho_lo > 0) | (su_table.rho_hi < 0)).sum())} of {len(su_table)}."
        ),
    ])
    return



if __name__ == "__main__":
    app.run()
