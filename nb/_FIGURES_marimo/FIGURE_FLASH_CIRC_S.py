import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # FLASH-seq validation-circularity nulls — reviewer point #4 (R1-7)

    Is the FLASH-seq "validation" (Fig 2C/2E) circular? The decisive,
    **inference-independent** evidence is the **Nr1d1-Venus protein** fit:
    fluorescence is measured optically and never enters phase inference, yet
    log-Venus is a clean cosine of the inferred phase (**R² ≈ 0.56**).

    R1-7's worry: *any* coherent latent ordering of the cells would, when regressed
    against mRNA, "recover" oscillating genes — so the axis need not be circadian.
    The test that answers it: order cells by a coherent **non-clock** axis and show
    the protein fit **does not** follow.

    Conditions (from `experiments/review/run_flash_phig_nulls.py`, run under the production
    soft prior `fix_phase=False, k_beta=2` at **1200 epochs**):

    | condition | φ_g regime | result |
    |---|---|---|
    | `reference` | true clock template, refit under the soft prior | Venus R² **≈ 0.56** (baseline) |
    | `random_genes` | 15 random NON-clock genes + made-up uniform φ (**20 seeds**) | **≈ 0.01–0.08** — a coherent non-clock ordering predicts nothing ⇒ **the decisive null** |
    | `phase_shuffle` | per-cell phases shuffled, no model (**20 seeds**) | **≈ 0.005** — statistical floor |

    **Headline.** `random_genes` (coherent but non-circadian) gives Venus R² ≈ 0 while
    `reference` gives ≈ 0.56 → the protein signal is specific to circadian phase, exactly
    refuting R1-7. The random axis is a *genuinely* coherent latent ordering — it recovers
    hundreds of "rhythmic" genes, including cell-cycle ones — yet it cannot predict the
    optically-measured protein.

    *(Earlier iterations also ran `unconstrained`, `global_shift` and `permuted` regimes.
    They were dropped: `permuted` in particular is not a clean null, because training
    re-converges a scrambled-clock template back toward the clock and its Venus R² stays
    high. The panels for those regimes are kept, commented out, below.)*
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

    import sys as _sys
    _HERE = os.path.dirname(os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO  # nb/_FIGURES_marimo/paths.py (repo root, trailing slash)

    RESULTS = REPO + "results/review/"  # outputs of experiments/review/run_flash_phig_nulls.py
    return REPO, RESULTS, mo, np, os, pd, plt


@app.cell
def _(RESULTS, os, pd):
    df = pd.read_csv(os.path.join(RESULTS, "flash_phig_nulls.csv"))
    _pc_path = os.path.join(RESULTS, "flash_phig_nulls_percell.csv")
    percell = pd.read_csv(_pc_path) if os.path.exists(_pc_path) else None
    _te_path = os.path.join(RESULTS, "flash_phig_nulls_template_expr.csv")
    template_expr = pd.read_csv(_te_path) if os.path.exists(_te_path) else None
    df
    return df, percell, template_expr


@app.cell
def _(REPO, RESULTS, np, os):
    # --- the NB count-based panels need the REAL FLASH-seq adata + the scRITMO GLM ---
    # Convention (matches nb/3T3/run_new.ipynb): the count panels are fit with the
    # negative-binomial GLM on the raw `spliced` counts (library-size offset) — NOT a
    # hand-rolled gaussian-on-log cosinor — and plotted as library-size-normalized
    # counts with the exponentiated fit, so amplitudes are interpretable. This is the
    # ONE place this notebook imports scritmo + loads the h5ad; the protein panels above
    # stay CSV-only / gaussian (they are not count based).
    import scanpy as _sc
    import scipy.sparse as _sps
    import scritmo as sr
    _FLASH = REPO + "data/tmp_3t3/circadian_yfp.h5ad"

    adata = _sc.read_h5ad(_FLASH)
    adata = adata[:, ~adata.var_names.duplicated()].copy()
    # self-consistent normalized layer: fraction of the spliced library (the offset the
    # NB fit uses), so exp(fit) lands on the same scale as the plotted scatter.
    _spl = adata.layers["spliced"]
    _lib = np.asarray(_spl.sum(1)).ravel()
    adata.layers["s_norm1"] = (
        _sps.csr_matrix(_spl.multiply(1.0 / _lib[:, None]))
        if _sps.issparse(_spl) else _spl / _lib[:, None]
    )
    return adata, sr


@app.cell
def _(adata, np, pd, sr, template_expr):
    # Re-fit each saved seed-gene set with the scRITMO GLM workhorse (NB on `spliced`,
    # library-size offset) -> a scritmo `Beta` per (condition, gene_set, SEED). `log2fc`
    # is the interpretable amplitude (log2 fold-change of the normalized rate); `r2` is
    # the NB / McFadden pseudo-R².
    #
    # The driver (--expr-all-seeds) saves one block per random draw, so template_expr now
    # holds ALL 20 random seeds. Each seed is its OWN inference with its OWN per-cell
    # phases, so the phase lookup MUST filter on seed -- without it, drop_duplicates would
    # silently pair every seed's genes with seed 0's phases.
    PANEL_C_SEED = 0   # the representative random draw shown in the expr-vs-phase scatter
    GENE_PICK_SEED = 0  # RNG for WHICH genes that scatter shows (fixed -> stable regens)
    _COLOR = {"clock": "tab:green", "random": "tab:brown"}

    def _cond_phase(condition, gene_set, seed):
        sub = (template_expr[(template_expr["condition"] == condition)
                             & (template_expr["gene_set"] == gene_set)
                             & (template_expr["seed"] == seed)]
               [["cell_id", "phase_h"]].drop_duplicates("cell_id").set_index("cell_id"))
        return sub.reindex(adata.obs_names)["phase_h"].values / 24 * 2 * np.pi

    # --- one NB GLM fit per saved (condition, gene_set, seed) --------------------
    _all_fits = []
    for (_cond, _gs, _seed), _grp in template_expr.groupby(
        ["condition", "gene_set", "seed"], sort=True
    ):
        _phi = _cond_phase(_cond, _gs, _seed)
        _par = sr.glm_gene_fit(adata, phases=_phi, genes=list(_grp["gene"].unique()),
                               layer="spliced", noise_model="nb", n_jobs=1)
        _all_fits.append(dict(condition=_cond, gene_set=_gs, seed=_seed,
                              color=_COLOR[_gs], phi=_phi, par=_par))

    # --- view 1: panel C -- ONE representative draw, a RANDOM (not top-amplitude) 5.
    # Showing the highest-log2fc genes would cherry-pick the most rhythmic-looking random
    # genes; a fixed-RNG draw shows a typical one instead.
    template_fits = []
    for _f in _all_fits:
        if _f["seed"] != PANEL_C_SEED:
            continue
        _rng = np.random.default_rng(GENE_PICK_SEED)
        _pick = _rng.choice(_f["par"].index.values,
                            size=min(5, len(_f["par"])), replace=False)
        # left-to-right ordering within the row is cosmetic; the SELECTION is random
        _genes = list(_f["par"].loc[_pick].sort_values("log2fc", ascending=False).index)
        template_fits.append(dict(_f, genes=_genes))

    # --- view 2: panels D/E -- pool every seed per gene set, so the random side is the
    # full null (20 draws x 15 genes = 300) rather than a single 15-gene anecdote.
    pooled_fits = []
    for _gs in ["clock", "random"]:
        _members = [_f for _f in _all_fits if _f["gene_set"] == _gs]
        if not _members:
            continue
        pooled_fits.append(dict(
            gene_set=_gs, color=_COLOR[_gs], n_seeds=len(_members),
            par=pd.concat([_f["par"] for _f in _members]),
        ))
    return PANEL_C_SEED, pooled_fits, template_fits


@app.cell
def _():
    # --- Conditions shown in the figure -------------------------------------
    # Subselect from the available regimes; edit this list to change which
    # conditions appear (as columns) in EVERY panel below.
    #   available (new soft-prior driver): reference, random_genes, phase_shuffle
    CONDITIONS = ["reference", "random_genes", "phase_shuffle"]
    COLORS = {
        "reference": "tab:green", "random_genes": "tab:brown",
        "phase_shuffle": "tab:gray",
        # legacy names (older result CSVs):
        "reference_fixed": "tab:green", "prod_refit": "tab:blue",
        "unconstrained": "tab:purple", "global_shift": "tab:orange",
        "permuted": "tab:red",
    }
    return COLORS, CONDITIONS


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The money shot — Venus protein R² across φ_g regimes

    `reference` / `unconstrained` (true axis) vs the nulls. The decisive contrast is
    **`random_genes`** (a coherent NON-clock ordering): it sits near zero, so the
    protein oscillation cannot be manufactured by *any* coherent latent axis — only
    the clock axis predicts the independent protein. `permuted` (clock labels
    shuffled) stays high because training re-finds the clock from the still-rhythmic
    genes; `phase_shuffle` is the trivial statistical floor.
    """)
    return


@app.cell
def _(COLORS, CONDITIONS, df, np, plt):
    def _money(df):
        # only selected conditions actually present in the data
        order = [c for c in CONDITIONS if c in df["condition"].unique()]
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for _i, _c in enumerate(order):
            _g = df[df["condition"] == _c]
            _y = _g["venus_r2"].values
            _x = np.full_like(_y, _i, dtype=float) + np.random.uniform(-0.12, 0.12, len(_y))
            ax.scatter(_x, _y, color=COLORS[_c], s=45, alpha=0.8, zorder=3,
                       edgecolor="k", linewidth=0.3)
            if len(_y) > 1:  # null / seed distribution: mean +/- sd
                ax.errorbar(_i, _y.mean(), yerr=_y.std(), color=COLORS[_c],
                            capsize=4, lw=1.5, zorder=2)
        # the reference baseline. The condition is "reference" -- the legacy
        # "reference_fixed" regime no longer exists, so looking it up drew nothing and
        # left legend() with no labelled artist. Must be drawn BEFORE legend().
        _ref = df.loc[df["condition"] == "reference", "venus_r2"]
        if not _ref.empty:
            ax.axhline(_ref.iloc[0], ls=":", color="grey", lw=1,
                       label=f"reference R\u00b2={_ref.iloc[0]:.2f}")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=25, ha="right")
        ax.set_ylabel("Nr1d1-Venus protein  R\u00b2  (vs inferred phase)")
        ax.set_title("Only a clock-gene ordering predicts the independent protein")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        return fig

    fig_money = _money(df)
    fig_money
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Per-cell scatter — log-Venus vs inferred phase, representative conditions
    """)
    return


@app.cell
def _(CONDITIONS, np, percell, plt):
    def _scatter(percell):
        if percell is None:
            return None
        conds = [c for c in CONDITIONS if c in percell["condition"].unique()]
        fig, axs = plt.subplots(1, len(conds), figsize=(3.1 * len(conds), 3.2),
                                sharey=True)
        if len(conds) == 1:
            axs = [axs]
        _xx = np.linspace(0, 24, 200)
        _aa = _xx / 24 * 2 * np.pi
        for _ax, _c in zip(axs, conds):
            _g = percell[percell["condition"] == _c]
            if "seed" in _g and _g["seed"].notna().any():
                _g = _g[_g["seed"] == _g["seed"].min()]
            _ph = _g["phase_h"].values
            _y = _g["venus_log"].values
            _ax.scatter(_ph, _y, s=4, alpha=0.4, rasterized=True)
            # 1-harmonic cosinor fit (matches the paper's Venus / gene fits)
            _th = _ph / 24 * 2 * np.pi
            _X = np.column_stack([np.ones_like(_th), np.cos(_th), np.sin(_th)])
            _coef = np.linalg.lstsq(_X, _y, rcond=None)[0]
            _yhat = _X @ _coef
            _ss_tot = np.sum((_y - _y.mean()) ** 2)
            _r2 = 1 - np.sum((_y - _yhat) ** 2) / _ss_tot if _ss_tot > 0 else float("nan")
            _fit = _coef[0] + _coef[1] * np.cos(_aa) + _coef[2] * np.sin(_aa)
            _ax.plot(_xx, _fit, color="red", lw=2)
            _ax.set_title(f"{_c}\nR\u00b2={_r2:.2f}", fontsize=9)
            _ax.set_xlabel("inferred phase [h]")
            _ax.set_xticks([0, 6, 12, 18, 24])
            _ax.spines[["top", "right"]].set_visible(False)
        axs[0].set_ylabel("log Venus fluorescence")
        fig.tight_layout()
        return fig

    fig_scatter = _scatter(percell)
    fig_scatter
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Rotation invariance — `global_shift` rotates the acrophase but keeps R²

    A global φ_g rotation by δ should leave gene-recovery / Venus R² **unchanged**
    and simply rotate the inferred Venus acrophase by δ (the inference is
    identifiable only up to a global rotation). This is the reviewer's check (a).
    """)
    return


@app.cell
def _():
    # def _rot(df):
    #     _g = df[df["condition"] == "global_shift"].sort_values("shift_h")
    #     _ref = df[df["condition"] == "reference_fixed"]
    #     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    #     # R² preserved
    #     ax1.scatter(_g["shift_h"], _g["venus_r2"], color="tab:orange", s=45, zorder=3)
    #     if not _ref.empty:
    #         ax1.axhline(_ref["venus_r2"].iloc[0], ls=":", color="grey",
    #                     label="reference (δ=0)")
    #     ax1.set_xlabel("global φ_g shift δ [h]")
    #     ax1.set_ylabel("Venus R²")
    #     ax1.set_title("R² invariant to global rotation")
    #     ax1.legend(frameon=False, fontsize=8)
    #     # acrophase rotates by δ
    #     ax2.scatter(_g["shift_h"], _g["venus_phase_h"], color="tab:orange", s=45, zorder=3)
    #     ax2.set_xlabel("global φ_g shift δ [h]")
    #     ax2.set_ylabel("inferred Venus acrophase [h]")
    #     ax2.set_title("Acrophase tracks the shift")
    #     for _ax in (ax1, ax2):
    #         _ax.spines[["top", "right"]].set_visible(False)
    #     fig.tight_layout()
    #     return fig

    # fig_rot = _rot(df)
    # fig_rot
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Genome-wide gene recovery — *why we lead with protein, not genes*

    NB fits on the raw `spliced` layer (library-size offset, `amp_thr=0.8`). This
    panel makes R1-7's concern concrete: **gene-recovery is not specific to the
    clock.** A coherent NON-clock axis (`random_genes`, which predicts the protein at
    R² ≈ 0.02) recovers on average *more* "rhythmic" genes (≈450, range 143–728) than
    the true clock (270), and those include **cell-cycle genes** (up to 36 — Cenpe,
    Prc1, Kif23…, the reviewer's named confound), whereas the true clock,
    `unconstrained`, and the reconverged `permuted` recover **zero** cell-cycle genes.
    `permuted` ≈ reference because training re-finds the clock (it is not a non-clock
    axis). The protein fit is the only read-out that cleanly separates clock from
    non-clock — hence it is the validation we foreground.
    """)
    return


@app.cell
def _():
    # def _recovery(df):
    #     _g = df[np.isfinite(df["n_rhythmic_BH"])].copy()
    #     if _g.empty:
    #         return None
    #     order = [c for c in CONDITIONS if c in _g["condition"].unique()]
    #     _agg = _g.groupby("condition").agg(
    #         n_rhythmic=("n_rhythmic_BH", "mean"),
    #         n_cc=("n_rhythmic_cellcycle", "mean")).reindex(order)
    #     fig, ax = plt.subplots(figsize=(6.4, 4.0))
    #     _x = range(len(order))
    #     ax.bar(_x, _agg["n_rhythmic"], color="tab:blue",
    #            label="rhythmic (BH<0.05, amp>=0.8)")
    #     ax.bar(_x, _agg["n_cc"], color="tab:red", label="of which cell-cycle")
    #     # individual seeds -> shows the random_genes spread (143-728)
    #     for _i, _c in enumerate(order):
    #         _ys = _g.loc[_g["condition"] == _c, "n_rhythmic_BH"].values
    #         if len(_ys) > 1:
    #             _xs = np.full_like(_ys, _i, dtype=float) + np.random.uniform(-0.15, 0.15, len(_ys))
    #             ax.scatter(_xs, _ys, color="k", s=18, zorder=3)
    #     ax.set_xticks(list(_x))
    #     ax.set_xticklabels(order, rotation=25, ha="right")
    #     ax.set_ylabel("genes recovered (NB, spliced)")
    #     ax.set_title("Gene-recovery is non-specific: a non-clock axis recovers cell-cycle genes")
    #     ax.legend(frameon=False, fontsize=8)
    #     ax.spines[["top", "right"]].set_visible(False)
    #     fig.tight_layout()
    #     return fig

    # fig_recovery = _recovery(df)
    # fig_recovery
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## R2-4 — expression vs phase, for the genes that *defined* the axis

    The reviewer's worry (R2-4): within one ZT the per-cell AE is large, so ordering
    cells along *any* coherent axis and plotting gene expression vs that order will
    "recover" an apparent oscillation — even if the axis is not circadian.

    This makes it concrete. Each panel shows a template gene's **library-size-normalized
    counts** against the phase **inferred from that same gene set**, with the **scRITMO
    negative-binomial GLM fit** overlaid (`sr.glm_gene_fit` → `sr.plot_circadian_data_and_fit`,
    `exp=True`) — the exact count-based fit the paper uses, *not* a hand-rolled
    gaussian-on-log cosinor. Panel titles report `log2FC` (the Beta `log2fc` amplitude)
    and the NB pseudo-R². Top row = **clock genes** along the `reference` axis (genuine
    circadian oscillation). Bottom row = **random non-clock genes** along the
    `random_genes` axis: they *do* trace a curve — that is exactly the circularity R2-4
    names — yet the inference-independent **Venus protein is flat** for this same axis
    (R² ≈ 0, money-shot panel above), and (next panels) their amplitude is far smaller.
    The phase axis is the abstract circular latent, labelled in radians `[0, 2π)`.

    **Which genes are shown:** 5 drawn at **random** (fixed RNG, `GENE_PICK_SEED`) from each
    15-gene set, from one representative random draw (`PANEL_C_SEED`). Deliberately *not*
    the top-amplitude 5 — ranking by `log2fc` would cherry-pick the most rhythmic-looking
    random genes and make the random row look better than a typical draw does.
    """)
    return


@app.cell
def _(adata, plt, sr, template_fits):
    # hours coords are the plot fn's native x-axis; the inferred phase is an abstract
    # circular latent, so we keep the (linear) coords but RELABEL the ticks in radians.
    _HRS = [0, 6, 12, 18, 24]
    _RAD = ["0", "π/2", "π", "3π/2", "2π"]

    def _expr_vs_phase(fits, n_genes=6):
        if not fits:
            return None
        fig, axs = plt.subplots(len(fits), n_genes,
                                figsize=(2.4 * n_genes, 2.5 * len(fits)),
                                squeeze=False)
        for _r, _f in enumerate(fits):
            _genes = _f["genes"][:n_genes]
            for _k in range(n_genes):
                _ax = axs[_r][_k]
                if _k >= len(_genes):
                    _ax.set_visible(False)
                    continue
                _gene = _genes[_k]
                # scRITMO NB GLM fit on library-size-normalized counts (exp=True)
                sr.plot_circadian_data_and_fit(
                    adata, _f["phi"], g=_gene, params_g=_f["par"], layer="s_norm1",
                    ax=_ax, exp=True, s=4, alpha=0.3, line_color="red", c=_f["color"],
                )
                _leg = _ax.get_legend()
                if _leg is not None:
                    _leg.remove()
                _lfc = float(_f["par"].loc[_gene, "log2fc"])
                _r2 = float(_f["par"].loc[_gene, "r2"])
                _ax.set_title(f"{_gene}\nlog2FC={_lfc:.1f}, R²={_r2:.2f}", fontsize=8)
                _ax.set_xticks(_HRS)
                _ax.set_xticklabels(_RAD)
                _ax.set_xlabel("")
                if _k > 0:
                    _ax.set_ylabel("")
                _ax.spines[["top", "right"]].set_visible(False)
            axs[_r][0].set_ylabel(f"{_f['gene_set']}\nnorm. counts", fontsize=9)
        for _k in range(n_genes):
            if axs[-1][_k].get_visible():
                axs[-1][_k].set_xlabel("inferred phase [rad]", fontsize=8)
        fig.tight_layout()
        return fig

    fig_expr = _expr_vs_phase(template_fits)
    fig_expr
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## R2-2 — amplitude is the tell: random "oscillations" are tiny

    The scatter above is the *qualitative* circularity argument; this is the
    *quantitative* one, and it cuts the other way for the reviewer. Yes, the random
    non-clock genes trace an apparent curve along the axis **they themselves
    defined** — but the **amplitude** of that curve is minuscule. Amplitude here is the
    `Beta.log2fc` from the **NB GLM** (`sr.glm_gene_fit`, `noise_model="nb"` on the
    `spliced` counts) — the log2 fold-change of the library-size-normalized expression
    rate, which is the interpretable amplitude scale (and the one the paper reports).
    We compare the **clock** genes (`reference` axis) against the **random** genes
    (`random_genes` axis).

    The clock set sits far above the random set: the genuine circadian program oscillates
    with real amplitude, while the "recovered" random oscillation is essentially flat — a
    near-degenerate fit to within-ZT scatter. So even the gene-expression read-out, not
    just the independent Venus protein, distinguishes the real clock axis from a coherent
    non-clock one.

    **This is the full null, not one draw.** The driver is run with `--expr-all-seeds`, so
    every one of the 20 random draws saves its own template genes *and* its own per-cell
    inferred phases. Each draw is re-fit against **its own** axis and the per-gene
    amplitudes are pooled → **n = 20 × 15 = 300 random genes** vs the 15 clock genes. So the
    random side here is a distribution over random axes, not a single lucky/unlucky set.
    """)
    return


@app.cell
def _(np, plt, pooled_fits):
    def _amp_box(fits):
        if not fits:
            return None
        # amplitude = Beta.log2fc from the NB GLM (log2 fold-change of the normalized rate),
        # pooled over every saved seed (random = the full 20-draw null)
        _vals = [_f["par"]["log2fc"].values for _f in fits]
        _colors = [_f["color"] for _f in fits]
        _labels = [f"{_f['gene_set']}\n(n={len(_f['par'])})" for _f in fits]

        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        _bp = ax.boxplot(_vals, widths=0.55, showfliers=False,
                         patch_artist=True, medianprops=dict(color="k", lw=1.5))
        for _patch, _col in zip(_bp["boxes"], _colors):
            _patch.set_facecolor(_col)
            _patch.set_alpha(0.35)
        for _i, (_v, _col) in enumerate(zip(_vals, _colors), start=1):
            _x = np.full_like(_v, _i, dtype=float) + np.random.uniform(-0.12, 0.12, len(_v))
            ax.scatter(_x, _v, color=_col, s=28, alpha=0.9, zorder=3,
                       edgecolor="k", linewidth=0.3)
            ax.text(_i, _v.max(), f"med {np.median(_v):.2f}",
                    ha="center", va="bottom", fontsize=8)
        if len(_vals) == 2 and all(len(_v) > 1 for _v in _vals):
            from scipy.stats import mannwhitneyu as _mwu
            _p = float(_mwu(_vals[0], _vals[1], alternative="two-sided").pvalue)
            _ptxt = "p < 0.001" if _p < 1e-3 else f"p = {_p:.3g}"
            _ymax = max(float(_v.max()) for _v in _vals)
            _ymin = min(float(_v.min()) for _v in _vals)
            _span = (_ymax - _ymin) or 1.0
            _bar, _tick = _ymax + 0.18 * _span, 0.03 * _span
            ax.plot([1, 1, 2, 2], [_bar, _bar + _tick, _bar + _tick, _bar],
                    lw=1.0, color="k")
            ax.text(1.5, _bar + _tick, _ptxt, ha="center", va="bottom", fontsize=8)
            ax.set_ylim(top=_bar + _tick + 0.15 * _span)
        ax.set_xticks(range(1, len(_labels) + 1))
        ax.set_xticklabels(_labels)
        ax.set_ylabel("amplitude  log2(fold-change)  [NB GLM]")
        ax.set_title("Seed-gene oscillation amplitude:\nclock vs random axis")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        return fig

    fig_amp = _amp_box(pooled_fits)
    fig_amp
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## R2-2 — the *within-seed-gene* R² is also worse for the random axis

    A second quantitative cut, again on the genes that **defined** the axis — but now
    on goodness-of-fit rather than amplitude. This is **not** the inference-independent
    Venus-protein R² (the money shot); it is the **NB-GLM pseudo-R²** (`Beta.r2`,
    McFadden) of each template gene's own count fit (the R² printed in the scatter
    above). This is the *most favorable* possible read for the circularity worry, because
    the axis was chosen to make these very genes look coherent — so if random genes were
    genuinely "recovered" as well as clock genes, their fit R² should match.

    They do not: the clock set explains far more of its own deviance than the random set.
    So even under the read-out most generous to R2-2, ordering cells by random non-clock
    genes yields a substantially poorer fit than the real clock axis — and (panel above) at
    a fraction of the amplitude. As with the amplitude panel, the random side pools all 20
    draws (n = 300 genes), each fit against its own axis.
    """)
    return


@app.cell
def _(np, plt, pooled_fits):
    def _r2_box(fits):
        if not fits:
            return None
        # NB-GLM (McFadden) pseudo-R² of each seed gene's own count fit -- NOT the protein
        # R². Pooled over every saved seed (random = the full 20-draw null).
        _vals = [_f["par"]["r2"].values[np.isfinite(_f["par"]["r2"].values)] for _f in fits]
        _colors = [_f["color"] for _f in fits]
        _labels = [f"{_f['gene_set']}\n(n={len(_v)})" for _f, _v in zip(fits, _vals)]

        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        _bp = ax.boxplot(_vals, widths=0.55, showfliers=False,
                         patch_artist=True, medianprops=dict(color="k", lw=1.5))
        for _patch, _col in zip(_bp["boxes"], _colors):
            _patch.set_facecolor(_col)
            _patch.set_alpha(0.35)
        for _i, (_v, _col) in enumerate(zip(_vals, _colors), start=1):
            _x = np.full_like(_v, _i, dtype=float) + np.random.uniform(-0.12, 0.12, len(_v))
            ax.scatter(_x, _v, color=_col, s=28, alpha=0.9, zorder=3,
                       edgecolor="k", linewidth=0.3)
            ax.text(_i, _v.max(), f"med {np.median(_v):.3f}",
                    ha="center", va="bottom", fontsize=8)
        if len(_vals) == 2 and all(len(_v) > 1 for _v in _vals):
            from scipy.stats import mannwhitneyu as _mwu
            _p = float(_mwu(_vals[0], _vals[1], alternative="two-sided").pvalue)
            _ptxt = "p < 0.001" if _p < 1e-3 else f"p = {_p:.3g}"
            _ymax = max(float(_v.max()) for _v in _vals)
            _ymin = min(float(_v.min()) for _v in _vals)
            _span = (_ymax - _ymin) or 1.0
            _bar, _tick = _ymax + 0.18 * _span, 0.03 * _span
            ax.plot([1, 1, 2, 2], [_bar, _bar + _tick, _bar + _tick, _bar],
                    lw=1.0, color="k")
            ax.text(1.5, _bar + _tick, _ptxt, ha="center", va="bottom", fontsize=8)
            ax.set_ylim(top=_bar + _tick + 0.15 * _span)
        ax.set_xticks(range(1, len(_labels) + 1))
        ax.set_xticklabels(_labels)
        ax.set_ylabel("seed-gene NB pseudo-R²  (count fit)")
        ax.set_title("Template-gene fit quality:\nclock vs random axis")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        return fig

    fig_r2 = _r2_box(pooled_fits)
    fig_r2
    return


@app.cell(hide_code=True)
def _(df):
    # text summary printed as a dataframe-style block
    _cols = ["condition", "venus_r2", "venus_phase_h", "nr1d1_rna_r2",
             "circ_corr_to_ref", "n_rhythmic_BH", "frac_rhythmic"]
    df.groupby("condition")[[c for c in _cols if c != "condition"]].mean().round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Assembled review (supplementary) figure

    Below, every non-commented panel above is composed into a single figure suitable
    as a supplementary figure for the rebuttal (saved as PNG + PDF in
    `plot/FIGURES/`). The painters re-use the exact plotting logic of the exploratory
    cells; the assembly mirrors `nb/1_unfix/FIGURE_unfix_supplement.py` (ax-accepting
    panel painters + a gridspec, with the multi-axes panels drawn into sub-gridspecs).
    Phase axes are the abstract radian phase `[0, 2π)`, consistent with the panels above.
    """)
    return


@app.cell
def _(np):
    # ------- panel painters (each draws into a supplied ax / sub-gridspec) -------
    # Plain parameter names only (ax/fig/...); marimo mangles `_`-prefixed names, so
    # any underscore local inside a cell-defined function must be assigned, never read
    # as a free global (see the repo marimo-underscore gotcha).
    _RAD_TICKS = [0, np.pi, 2 * np.pi]
    _RAD_LABELS = ["0", "π", "2π"]

    def _cosinor(phase_rad, y):
        """(coef, R²) of a 1-harmonic fit y ~ 1 + cos(θ) + sin(θ), θ in radians."""
        X = np.column_stack([np.ones_like(phase_rad), np.cos(phase_rad), np.sin(phase_rad)])
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        ss = np.sum((y - y.mean()) ** 2)
        r2 = float(1 - np.sum((y - X @ coef) ** 2) / ss) if ss > 0 else float("nan")
        return coef, r2

    def panel_money(ax, df, colors, conditions):
        order = [c for c in conditions if c in df["condition"].unique()]
        for i, c in enumerate(order):
            y = df[df["condition"] == c]["venus_r2"].values
            x = np.full_like(y, i, dtype=float) + np.random.uniform(-0.12, 0.12, len(y))
            ax.scatter(x, y, color=colors[c], s=40, alpha=0.85, zorder=3,
                       edgecolor="k", linewidth=0.3)
            if len(y) > 1:
                ax.errorbar(i, y.mean(), yerr=y.std(), color=colors[c],
                            capsize=4, lw=1.5, zorder=2)
        ref = df.loc[df["condition"] == "reference", "venus_r2"].values
        if len(ref):
            ax.axhline(ref[0], ls=":", color="grey", lw=1, label=f"reference R²={ref[0]:.2f}")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=25, ha="right")
        ax.set_ylabel("Nr1d1-Venus protein R²")
        ax.set_title("Only a clock ordering predicts the independent protein",
                     fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    def panel_template_box(ax, fits, metric):
        """metric='log2fc' -> NB amplitude (log2 fold-change); metric='r2' -> NB pseudo-R².
        Reads the per-set scRITMO Beta `fits` (no hand-rolled cosinor)."""
        if not fits:
            return
        vals = [f["par"][metric].values for f in fits]
        vals = [v[np.isfinite(v)] for v in vals]
        colors = [f["color"] for f in fits]
        labels = [f"{f['gene_set']}\n(n={len(v)})" for f, v in zip(fits, vals)]
        bp = ax.boxplot(vals, widths=0.55, showfliers=False, patch_artist=True,
                        medianprops=dict(color="k", lw=1.5))
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.35)
        for i, (v, col) in enumerate(zip(vals, colors), start=1):
            x = np.full_like(v, i, dtype=float) + np.random.uniform(-0.12, 0.12, len(v))
            ax.scatter(x, v, color=col, s=24, alpha=0.9, zorder=3,
                       edgecolor="k", linewidth=0.3)
            fmt = f"med {np.median(v):.2f}" if metric == "log2fc" else f"med {np.median(v):.3f}"
            ax.text(i, v.max(), fmt, ha="center", va="bottom", fontsize=8)
        # two-sided Mann-Whitney U (clock vs random gene set), drawn as a sig-bar
        if len(vals) == 2 and all(len(v) > 1 for v in vals):
            from scipy.stats import mannwhitneyu
            pval = float(mannwhitneyu(vals[0], vals[1], alternative="two-sided").pvalue)
            ptxt = "p < 0.001" if pval < 1e-3 else f"p = {pval:.3g}"
            ymax = max(float(v.max()) for v in vals)
            ymin = min(float(v.min()) for v in vals)
            span = (ymax - ymin) or 1.0
            bar = ymax + 0.18 * span
            tick = 0.03 * span
            ax.plot([1, 1, 2, 2], [bar, bar + tick, bar + tick, bar],
                    lw=1.0, color="k")
            ax.text(1.5, bar + tick, ptxt, ha="center", va="bottom", fontsize=8)
            ax.set_ylim(top=bar + tick + 0.15 * span)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels)
        if metric == "log2fc":
            ax.set_ylabel("amplitude log2(FC) [NB GLM]")
            ax.set_title("Seed-gene oscillation amplitude", fontsize=10, loc="left")
        else:
            ax.set_ylabel("seed-gene NB pseudo-R²")
            ax.set_title("Seed-gene fit quality", fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)

    def panel_venus_scatter(fig, subspec, percell, conditions):
        """Per-cell log-Venus vs inferred phase, one sub-axis per condition. Returns
        the first axis (for the panel letter)."""
        if percell is None:
            return None
        conds = [c for c in conditions if c in percell["condition"].unique()]
        sub_gs = subspec.subgridspec(1, len(conds), wspace=0.18)
        aa = np.linspace(0, 2 * np.pi, 200)
        axes = []
        for j, c in enumerate(conds):
            ax = fig.add_subplot(sub_gs[0, j], sharey=(axes[0] if axes else None))
            g = percell[percell["condition"] == c]
            if "seed" in g and g["seed"].notna().any():
                g = g[g["seed"] == g["seed"].min()]
            ph = g["phase_h"].values / 24 * 2 * np.pi
            y = g["venus_log"].values
            ax.scatter(ph, y, s=4, alpha=0.4, rasterized=True, color="tab:gray")
            coef, r2 = _cosinor(ph, y)
            ax.plot(aa, coef[0] + coef[1] * np.cos(aa) + coef[2] * np.sin(aa),
                    color="red", lw=2)
            ax.set_title(f"{c}\nR²={r2:.2f}", fontsize=9)
            ax.set_xlabel("inferred phase [rad]", fontsize=8)
            # Log fluorescence (a.u.)
            ax.set_xticks(_RAD_TICKS)
            ax.set_xticklabels(_RAD_LABELS)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("Log fluorescence (a.u.)")
            axes.append(ax)
        return axes[0] if axes else None

    def panel_expr_grid(fig, subspec, adata, sr, fits, n_genes=5):
        """Expr-vs-phase for the top-amplitude seed genes: clock row + random row, drawn
        with the scRITMO NB GLM fit on library-size-normalized counts (`exp=True`).
        Hours coords relabelled in radians. Returns the first (top-left) axis."""
        if not fits:
            return None
        # hours coords (the plot fn's native axis) relabelled in radians
        hrs, rad = [0, 6, 12, 18, 24], ["0", "π/2", "π", "3π/2", "2π"]
        sub_gs = subspec.subgridspec(len(fits), n_genes, wspace=0.35, hspace=0.6)
        first = None
        for r, f in enumerate(fits):
            genes = f["genes"][:n_genes]
            for k in range(n_genes):
                ax = fig.add_subplot(sub_gs[r, k])
                if first is None:
                    first = ax
                if k >= len(genes):
                    ax.set_visible(False)
                    continue
                gene = genes[k]
                sr.plot_circadian_data_and_fit(
                    adata, f["phi"], g=gene, params_g=f["par"], layer="s_norm1",
                    ax=ax, exp=True, s=3, alpha=0.3, line_color="red", c=f["color"],
                )
                leg = ax.get_legend()
                if leg is not None:
                    leg.remove()
                ax.set_title(f"{gene}\nlog2FC={float(f['par'].loc[gene, 'log2fc']):.1f}",
                             fontsize=8)
                ax.set_xticks(hrs)
                ax.set_xticklabels(rad, fontsize=7)
                ax.set_xlabel("")
                ax.set_ylabel("")
                ax.spines[["top", "right"]].set_visible(False)
                if k == 0:
                    ax.set_ylabel(f"{f['gene_set']}\nnorm. counts", fontsize=9)
                if r == len(fits) - 1:
                    ax.set_xlabel("phase [rad]", fontsize=7)
        return first

    return (
        panel_expr_grid,
        panel_money,
        panel_template_box,
        panel_venus_scatter,
    )


@app.cell
def _(template_fits):
    template_fits
    return


@app.cell
def _(
    COLORS,
    CONDITIONS,
    adata,
    df,
    panel_expr_grid,
    panel_money,
    panel_template_box,
    panel_venus_scatter,
    percell,
    plt,
    pooled_fits,
    sr,
    template_fits,
):
    fig_panel = plt.figure(figsize=(17, 15))
    _outer = fig_panel.add_gridspec(3, 6, height_ratios=[1.0, 1.3, 1.0],
                                    hspace=0.55, wspace=0.75)

    _axA = fig_panel.add_subplot(_outer[0, 0:2])
    panel_money(_axA, df, COLORS, CONDITIONS)
    _axB = panel_venus_scatter(fig_panel, _outer[0, 2:6], percell, CONDITIONS)
    # C: one representative random draw (a random 5 of its genes); D/E: ALL seeds pooled
    _axC = panel_expr_grid(fig_panel, _outer[1, :], adata, sr, template_fits, n_genes=5)
    _axD = fig_panel.add_subplot(_outer[2, 0:3])
    panel_template_box(_axD, pooled_fits, "log2fc")
    _axE = fig_panel.add_subplot(_outer[2, 3:6])
    panel_template_box(_axE, pooled_fits, "r2")

    for _lab, _ax in {"A": _axA, "B": _axB, "C": _axC,
                      "D": _axD, "E": _axE}.items():
        if _ax is not None:
            _ax.text(-0.06, 1.12, _lab, transform=_ax.transAxes, fontsize=18,
                     fontweight="bold", va="bottom", ha="right")

    # fig_panel.suptitle(
    #     "FLASH-seq circularity nulls — the inferred axis is circadian, not an artifact",
    #     fontsize=14, y=0.995)
    fig_panel
    return (fig_panel,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Figure caption

    **Supplementary figure — the FLASH-seq phase axis is circadian, not a coherent
    non-clock artifact (Reviewer points R1-7 / R2-2/R2-4).** All read-outs come from
    re-running the *real* FLASH-seq inference (`run_flash_phig_nulls.py`) under the
    production soft Von-Mises φ_g prior (`fix_phase=False, k_beta=2`) for three regimes:
    **reference** (true Clock-Reference template — the correct axis), **random_genes**
    (a prior centred on random NON-clock genes with made-up phases — a coherent but
    non-circadian axis; N seeds), and **phase_shuffle** (per-cell reference phases
    shuffled, no model — the statistical floor). Phase is shown as the abstract circular
    latent in radians `[0, 2π)`.

    **(A) The money shot — Nr1d1-Venus protein R².** Venus fluorescence is measured
    optically and never enters the inference, so its harmonic R² vs the inferred phase is
    inference-independent (gaussian fit — it is not count based). Only the clock ordering
    predicts it (≈ 0.56); the coherent non-clock axis sits at ≈ 0 — no latent ordering
    can manufacture the protein oscillation. **(B)** Per-cell log-Venus vs inferred phase
    for each regime (red = 1-harmonic fit) — the protein cosine is present only for
    `reference`.

    **(C) The circularity, made concrete (R2-4).** Library-size-normalized counts of the
    genes that *defined* each axis vs the phase they themselves produced, with the **scRITMO
    NB GLM** fit overlaid (`sr.glm_gene_fit` → `sr.plot_circadian_data_and_fit`, `exp=True`).
    Top: clock; bottom: random. The 5 genes per row are drawn at **random** (fixed RNG) from
    each 15-gene set — *not* ranked by amplitude, which would cherry-pick the most
    rhythmic-looking random genes — and come from one representative random draw. The random
    genes *do* trace an apparent curve, exactly the circularity the reviewer names — yet
    (A) the independent protein is flat for that same axis, and their amplitude is far
    smaller (panel D).

    **(D, E) Amplitude and fit-quality separate the axes (R2-2),** both from the NB GLM
    (not a hand-rolled gaussian-on-log cosinor), and both **pooled over all 20 random draws**
    — each draw re-fit against its own axis, giving n = 20 × 15 = **300 random genes** vs the
    15 clock genes, so the random side is a distribution over random axes rather than one
    draw. **(D)** Per-gene amplitude as the Beta `log2fc` (log2 fold-change of the normalized
    rate): the random axis oscillates far less. **(E)** Per-gene NB (McFadden) pseudo-R²:
    even on the genes most favourable to the circularity worry — the very genes the axis was
    built to make coherent — the random axis fits substantially worse. Medians and the
    Mann-Whitney p are printed on the panels.
    """)
    return


@app.cell
def _(REPO, fig_panel, mo, os):
    # Supplementary Figure S6 -> plot/FIGURES/S_FIGURE_FLASH_CIRC.{png,pdf,svg}
    _outdir = os.path.join(REPO, "plot", "FIGURES")
    os.makedirs(_outdir, exist_ok=True)
    _png = os.path.join(_outdir, "S_FIGURE_FLASH_CIRC.png")
    _pdf = os.path.join(_outdir, "S_FIGURE_FLASH_CIRC.pdf")
    _svg = os.path.join(_outdir, "S_FIGURE_FLASH_CIRC.svg")

    fig_panel.savefig(_png, dpi=200, bbox_inches="tight")
    fig_panel.savefig(_pdf, bbox_inches="tight")
    fig_panel.savefig(_svg, bbox_inches="tight")
    mo.md(f"Saved → `{os.path.normpath(_png)}`  and  `.pdf`")
    _outdir
    return


if __name__ == "__main__":
    app.run()
