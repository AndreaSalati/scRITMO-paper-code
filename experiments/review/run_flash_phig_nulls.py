"""
FLASH-seq validation-circularity nulls -- reviewer points R1-7 and R2-4 in
rebuttal-plan.md. See WORK/scRITMO/Review/claude/4_circularity_nulls.md.

R1-7 asks whether the FLASH-seq "validation" (Fig 2C/2E: recovery of rhythmic genes
along scRitmo-inferred phase) is circular. R2-4 makes the same worry concrete: within a
single ZT the per-cell AE is large, so ANY coherent ordering of cells will "recover" an
apparent oscillation when you plot gene expression against the inferred phase -- the
oscillation need not reflect a correct circadian axis.

The decisive, inference-INDEPENDENT evidence is the Nr1d1-Venus PROTEIN fit: fluorescence
is measured optically, it never enters the phase inference, yet log-Venus is a clean
cosine of the inferred phase (R^2 ~ 0.55). A coherent latent ordering alone cannot
manufacture a protein oscillation; only a circadian axis can.

This driver re-runs the REAL FLASH-seq inference under the PRODUCTION soft-prior default
(fix_phase=False, k_beta=2 -- the repo default since the 2026-06 soft Von-Mises migration)
for three conditions, and for each measures the Venus protein harmonic R^2 (the money
shot), the Nr1d1 mRNA R^2, and the genome-wide rhythmic-gene recovery (count + the actual
recovered gene identities):

  reference     : k_beta=2, true Clock-Reference template -> the correct axis. Defines
                  ref_phases (for phase_shuffle + circ_corr_to_ref), the Venus baseline,
                  and the real recovered-gene set (genuine clock outputs).
  random_genes  : k_beta=2 prior centered on random NON-clock genes with made-up uniform
                  phases (N seeds) -> the circular axis. The model orders cells by a
                  random combination of non-rhythmic expression. Plotting those genes'
                  expression vs the phase THEY defined looks "rhythmic" (the R2-4 artifact),
                  it recovers many genome-wide "cyclers" (but NONSENSE identities -- cell
                  cycle / random, not clock), yet the independent Venus protein stays flat.
  phase_shuffle : shuffle the per-cell reference phases across cells, refit Venus (NO model
                  fit) -> pure statistical / false-positive floor. Genome recovery here is
                  the ~5% BH false-positive baseline.

For the R2-4 plot we additionally save, per cell, the inferred phase paired with the
expression of the TEMPLATE genes -- clock genes (reference run) and random genes
(random_genes run) -- so expression-vs-phase can be drawn directly.

NB: this is NOT a simulation -- it runs the real model on the real FLASH-seq adata.
It reuses the production hyperparameters from nb/3T3/run_new.ipynb (n_theta=48,
kill_amps=True, init_mean=True, counts=read_counts). Only the phi_g template / k_beta
change between conditions.

Outputs (results/review/):
  flash_phig_nulls.csv              -- one row per fitted model (condition x seed)
  flash_phig_nulls_percell.csv      -- per-cell inferred phase + log-Venus (fluo cells;
                                       for the Venus scatter panels)
  flash_phig_nulls_genes.csv        -- WHICH genes each axis recovers as rhythmic
                                       (condition x seed): real clock outputs vs nonsense
  flash_phig_nulls_template_expr.csv-- per-cell phase + template-gene expression over ALL
                                       cells (R2-4: expr vs phase, clock vs random)
  flash_phig_nulls_template.csv     -- the template gene list + imposed (prior) phase and
                                       the refit phase the soft prior allowed

Usage (heavy -- one full inference per reference + random seed):
  python run_flash_phig_nulls.py --device auto
  # CPU box, parallel across the random_genes + phase_shuffle units:
  python run_flash_phig_nulls.py --device cpu --n-workers 6
  # quick smoke (don't trust the numbers, just checks the plumbing):
  python run_flash_phig_nulls.py --device cpu --n-epochs 40 \
      --n-random-seeds 2 --n-shuffle 2 --genome-seeds 1
"""

import argparse
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scanpy as sc
import torch

import scritmo as sr
from scritmo import rh  # 24 / (2*pi): radians -> hours
from scritmo.ml import warmup_and_train

from _sim_common import pick_device, save_result
from paths import RESULTS_DIR, FLASH_DATA as DATA_PATH, CCG_REPO_PATH as CCG_PATH  # repo-relative

HERE = os.path.dirname(os.path.abspath(__file__))

# Production hyperparameters, copied verbatim from run_new.ipynb cell 16.
PROD = dict(
    context_mode="none",
    noise_model="nb",
    batch_size=128,
    n_theta=48,
    kill_amps=True,
    init_mean=True,
)
DEFAULT_KBETA = 2.0  # soft Von-Mises phi_g prior (repo default since 2026-06 migration)

# Known cell-cycle genes -- the reviewer flags these as a confounding latent variable
# in unsynchronised fibroblasts (Cenpe, Prc1, Kif23, ...). We tag recovered genes so
# the gene-level recovery can be reported with the cell-cycle fraction broken out.
CELL_CYCLE_GENES = {
    "Cenpe",
    "Cenpa",
    "Cenpf",
    "Prc1",
    "Kif23",
    "Kif11",
    "Kif20a",
    "Cdc45",
    "Ckap2l",
    "Ckap2",
    "Anln",
    "Mki67",
    "Top2a",
    "Ccnb1",
    "Ccnb2",
    "Ccna2",
    "Cdk1",
    "Birc5",
    "Bub1",
    "Bub1b",
    "Aurka",
    "Aurkb",
    "Nusap1",
    "Tpx2",
    "Ube2c",
    "Cks2",
    "Cks1b",
    "Pcna",
    "Mcm2",
    "Mcm3",
    "Mcm4",
    "Mcm5",
    "Mcm6",
    "Mcm7",
    "Ccne2",
    "Cdc20",
    "Plk1",
    "Cenpk",
    "Spc25",
    "Ndc80",
    "Knl1",
}


# --------------------------------------------------------------------------- #
# phi_g template construction.
#
# CRITICAL (gotcha 9, learned the hard way): editing the `phase` column ALONE is
# NOT enough here.  warmup_and_train runs with kill_amps=True, whose Beta.kill_amps
# scales a_1/b_1 by eps and then calls get_amp(inplace=True), which RE-DERIVES
# `phase = atan2(b_1, a_1)` from the (unchanged) cartesian coefficients -- silently
# restoring the reference acrophases and erasing any edit made to `phase` alone.
#
# So we manipulate the CARTESIAN form and keep the polar form consistent: scaling
# a_1/b_1 preserves their angle, so the target phase survives kill_amps. We set
# a_1 = amp*cos(phi), b_1 = amp*sin(phi) (amp magnitude is irrelevant -- kill_amps
# zeros it and training re-learns it under the soft prior).
# --------------------------------------------------------------------------- #
def _set_phase(beta, new_phase_rad):
    """Return a copy with acrophases set to new_phase_rad, written CONSISTENTLY into
    both the cartesian (a_1/b_1) and polar (phase/amp) forms so kill_amps/get_amp
    cannot revert it. Single-harmonic template (nh=1)."""
    b = beta.copy()
    amp = b["amp"].values.astype(float)
    ph = np.asarray(new_phase_rad, dtype=float) % (2 * np.pi)
    b["a_1"] = amp * np.cos(ph)
    b["b_1"] = amp * np.sin(ph)
    b["phase"] = ph
    return b


def random_gene_template(params_g, candidate_genes, rng, n_genes):
    """Build a template from `n_genes` random NON-clock genes with MADE-UP uniform
    acrophases. This removes circadian gene identity entirely: the genes are (mostly)
    non-rhythmic, so their assigned phases are arbitrary and -- under the soft k_beta=2
    prior -- the inferred phase orders cells by a random combination of non-rhythmic
    expression, i.e. by whatever depth / cell-state confound exists, NOT by the clock.
    This is the R2-4 "wrong axis": plotting these genes' expression vs the phase they
    defined will look rhythmic (circular), while the independent Venus protein does not.

    Construction mirrors the reference condition so it is apples-to-apples: amplitudes
    are set to a nominal value then killed by kill_amps and re-learned in training; a_0
    (the mean) is re-fit by init_mean; the (random) phase is the prior center. Row
    structure is borrowed from the clock Beta (sampled with replacement so n_genes may
    exceed the template size) and re-indexed to the chosen genes."""
    chosen = list(rng.choice(candidate_genes, size=n_genes, replace=False))
    base = params_g.iloc[rng.integers(0, len(params_g), size=n_genes)].copy()
    base.index = pd.Index(chosen, name=params_g.index.name)
    base["amp"] = float(np.median(params_g["amp"].values))
    phases = rng.uniform(0, 2 * np.pi, size=n_genes)
    return _set_phase(base, phases)


# --------------------------------------------------------------------------- #
# circular helpers
# --------------------------------------------------------------------------- #
def circ_corr(a, b):
    """Jammalamadaka-Sarma circular correlation (a, b in radians)."""
    a, b = np.asarray(a), np.asarray(b)
    abar = np.arctan2(np.sin(a).mean(), np.cos(a).mean())
    bbar = np.arctan2(np.sin(b).mean(), np.cos(b).mean())
    sa, sb = np.sin(a - abar), np.sin(b - bbar)
    denom = np.sqrt(np.sum(sa**2) * np.sum(sb**2))
    return float(np.sum(sa * sb) / denom) if denom > 0 else np.nan


def resultant_2h(phases_rad):
    """2nd-harmonic resultant length |mean(exp(2iθ))| of the inferred-phase
    DISTRIBUTION. This is the attractor-collapse diagnostic: a scrambled template
    folds the cycle onto ~2 antipodal phase clusters, which a 1-harmonic Venus
    cosine can still fit (so venus_r2 stays moderate) but which shows up here as a
    high 2nd-harmonic concentration. For a broadly-distributed (correct, unsync)
    solution this is ~0; for the 2-cluster collapse it is large. (The 1st-harmonic
    resultant misses it because two antipodal clusters cancel.)"""
    p = np.asarray(phases_rad, dtype=float)
    return float(np.hypot(np.cos(2 * p).mean(), np.sin(2 * p).mean()))


# --------------------------------------------------------------------------- #
# read-outs computed from a fitted model's per-cell phases
# --------------------------------------------------------------------------- #
def venus_protein_fit(adata, phases_rad):
    """Harmonic (gaussian) fit of log1p Nr1d1-Venus fluorescence vs inferred phase.
    Fluorescence is an OPTICAL measurement, independent of the inference -- this is
    the inference-independent validation. Returns (r2, acrophase_h, pvalue, n_cells).

    Mirrors FIGURE_CELLS_FISH.ipynb cell 19/24: build a 1-feature AnnData of
    log-Venus and glm_gene_fit it against `phases`. Cells with missing fluorescence
    are dropped and `phases` is subset to match."""
    fluo = adata.obs["Nr1d1_fluo"].values.astype(float)
    mask = np.isfinite(fluo)
    fluo_log = np.log1p(fluo[mask])
    a2 = sc.AnnData(X=fluo_log.reshape(-1, 1))
    a2.var_names = ["Nr1d1_fluo_log"]
    fit = sr.glm_gene_fit(
        a2,
        phases=np.asarray(phases_rad)[mask],
        genes=["Nr1d1_fluo_log"],
        layer=None,
        n_jobs=1,
        noise_model="gaussian",
    )
    row = fit.loc["Nr1d1_fluo_log"]
    return (
        float(row["r2"]),
        float(row["phase"] * rh),
        float(row["pvalue"]),
        int(mask.sum()),
    )


def nr1d1_rna_fit(adata, phases_rad):
    """Harmonic (gaussian) fit of log-normalized Nr1d1 mRNA vs inferred phase, on the
    `s_log` layer -- matching FIGURE_CELLS_FISH.ipynb cell 23. Returns (r2, acrophase_h).
    mRNA DOES enter the inference, so unlike Venus this is not inference-independent --
    reported for context / the protein-vs-mRNA phase lag."""
    fit = sr.glm_gene_fit(
        adata,
        phases=np.asarray(phases_rad),
        genes=["Nr1d1"],
        layer="s_log",
        n_jobs=1,
        noise_model="gaussian",
    )
    row = fit.loc["Nr1d1"]
    return float(row["r2"]), float(row["phase"] * rh)


def genome_recovery(adata, phases_rad, counts, bh_alpha=0.05, amp_thr=0.8, n_jobs=-1):
    """Genome-wide rhythmic-gene recovery against inferred phases.

    Uses the **NB** noise model on the raw `spliced` counts layer with the
    library-size offset (`counts`) -- the genome-wide setting in the paper.
    (Only the protein and its matched Nr1d1 mRNA panel use gaussian-on-`s_log`,
    for consistency with the optically-measured Venus; everything genome-wide is
    NB/counts.) Count genes recovered as rhythmic (BH-corrected p < alpha, with an
    amplitude floor `amp_thr` -- on the NB log scale, paper value 0.8). Returns a
    dict incl. the cell-cycle fraction among recovered genes (the R1-7 confound)."""
    fit = sr.glm_gene_fit(
        adata,
        phases=np.asarray(phases_rad),
        genes=None,
        layer="spliced",
        counts=counts,
        n_jobs=n_jobs,
        noise_model="nb",
    )
    fit = fit.dropna(subset=["pvalue_correctedBH"])
    n_tested = int(len(fit))
    sig = fit[(fit["pvalue_correctedBH"] < bh_alpha) & (fit["amp"] >= amp_thr)]
    n_sig = int(len(sig))
    cc_mask = sig.index.isin(CELL_CYCLE_GENES)
    out = dict(
        n_genes_tested=n_tested,
        n_rhythmic_BH=n_sig,
        frac_rhythmic=(n_sig / n_tested if n_tested else np.nan),
        n_rhythmic_cellcycle=int(cc_mask.sum()),
    )
    # WHICH genes (not just how many): the recovered identities, so we can show
    # the random-template set is a DIFFERENT program (genes co-varying with the
    # random predictors, e.g. cell cycle) rather than the circadian set.
    sig_genes = pd.DataFrame({
        "gene": np.asarray(sig.index),
        "amp": sig["amp"].values,
        "phase_h": (sig["phase"].values * rh) % 24,
        "is_cellcycle": cc_mask,
    })
    return out, sig_genes


# --------------------------------------------------------------------------- #
# R2-4 artifact: per-cell template-gene expression paired with inferred phase
# --------------------------------------------------------------------------- #
def template_expr_rows(adata, phases_rad, genes, condition, seed, gene_set):
    """Long-format per-cell expression (s_log) of `genes`, paired with the inferred
    phase, over ALL cells. This is the R2-4 deliverable: expression-vs-phase for the
    very genes that defined the axis -- clock genes (reference) truly oscillate; random
    genes "oscillate" only circularly along their own ordering. `s_log` is sparse CSR,
    so we subset the columns then densify the small (n_cells x k_genes) submatrix."""
    genes = [g for g in genes if g in adata.var_names]
    idx = [adata.var_names.get_loc(g) for g in genes]
    sub = adata.layers["s_log"][:, idx]
    sub = sub.toarray() if hasattr(sub, "toarray") else np.asarray(sub)  # (Nc, k)
    phase_h = np.asarray(phases_rad, dtype=float) * rh
    cell_id = np.asarray(adata.obs_names)
    n_cells, k = sub.shape
    return pd.DataFrame(
        dict(
            condition=condition,
            seed=seed,
            gene_set=gene_set,
            cell_id=np.repeat(cell_id, k),
            phase_h=np.repeat(phase_h, k),
            gene=np.tile(genes, n_cells),
            expr_slog=sub.reshape(-1),
        )
    )


def template_rows(cmodel, template_beta, condition, seed, gene_set):
    """Per-template-gene record of the imposed (prior) phase vs the phase the soft
    prior actually let the gene refit to. Documents what the random template was and
    where it landed. NB the refit phi_g are identifiable only up to a global rotation
    (gotcha 10), so refit_phase_h is meaningful as a SET/relative pattern, not absolute;
    the expression-vs-phase plot is internally gauge-consistent and needs no alignment."""
    par_dict = cmodel.get_parameter_dataframe_context()
    refit = next(iter(par_dict.values()))  # single context (context_mode="none")
    rows = []
    for g in template_beta.index:
        refit_ph = (
            float(refit.loc[g, "phase"]) * rh % 24 if g in refit.index else np.nan
        )
        rows.append(
            dict(
                condition=condition,
                seed=seed,
                gene_set=gene_set,
                gene=g,
                prior_phase_h=float(template_beta.loc[g, "phase"]) * rh % 24,
                refit_phase_h=refit_ph,
                imposed_amp=float(template_beta.loc[g, "amp"]),
            )
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# one model fit
# --------------------------------------------------------------------------- #
def fit_one(adata, params_g, counts, context, fix_phase, k_beta, n_epochs, device):
    """Fit one model and return (per-cell MAP phases [radians, length n_cells, row-aligned
    to adata.obs_names], cmodel). warmup_and_train already runs final inference."""
    cmodel, *_ = warmup_and_train(
        adata,
        params_g.copy(),
        context=context,
        fix_phase=fix_phase,
        k_beta=k_beta,
        counts=counts,
        n_epochs=n_epochs,
        device=device,
        return_data=True,
        **PROD,
    )
    return np.asarray(cmodel.post_mode_c, dtype=float), cmodel


# --------------------------------------------------------------------------- #
# one unit of work: all read-outs + artifacts for a single (condition, seed)
#
# PURE function (no shared mutable state) so it runs IDENTICALLY whether called in
# the main process or inside a worker. Returns only picklable pieces the caller
# accumulates. This is what makes --n-workers parallelism safe here.
# --------------------------------------------------------------------------- #
def compute_unit(
    adata,
    phases,
    *,
    condition,
    seed,
    fix_phase,
    k_beta,
    n_epochs,
    do_genome,
    save_cells,
    ref_phases,
    ref_set,
    n_jobs_genome=-1,
    cmodel=None,
    template_beta=None,
    gene_set=None,
    save_expr=False,
    bh_alpha=0.05,
    amp_thr=0.8,
):
    """Compute every read-out for ONE (condition, seed) from its per-cell `phases`.
    `ref_set` is the reference recovered-gene set for the overlap metric; pass None for
    the reference unit itself (it then overlaps with its own set). Returns a dict:
      row, percell, sig_genes, template_expr, template, rec_set."""
    v_r2, v_ph, v_p, v_n = venus_protein_fit(adata, phases)
    r_r2, r_ph = nr1d1_rna_fit(adata, phases)
    row = dict(
        condition=condition,
        fix_phase=bool(fix_phase),
        k_beta=(np.nan if k_beta is None else float(k_beta)),
        shift_h=np.nan,  # retained (always NaN) for output-column compatibility
        seed=seed,
        n_epochs=n_epochs,
        venus_r2=v_r2,
        venus_phase_h=v_ph,
        venus_pvalue=v_p,
        venus_n_cells=v_n,
        nr1d1_rna_r2=r_r2,
        nr1d1_rna_phase_h=r_ph,
        circ_corr_to_ref=(np.nan if ref_phases is None else circ_corr(phases, ref_phases)),
        phase_2h_R=resultant_2h(phases),  # attractor-collapse diagnostic
    )
    sig_genes_out = None
    rec_set = None
    if do_genome:
        counts = np.asarray(adata.X.sum(1)).squeeze()  # read_counts (deterministic)
        gr, sig_genes = genome_recovery(
            adata, phases, counts, bh_alpha=bh_alpha, amp_thr=amp_thr,
            n_jobs=n_jobs_genome,
        )
        row.update(gr)
        rec_set = set(sig_genes["gene"])
        # overlap vs the reference recovered set (self for the reference unit).
        ref_for_overlap = rec_set if condition == "reference" else ref_set
        if ref_for_overlap and rec_set:
            inter = len(rec_set & ref_for_overlap)
            union = len(rec_set | ref_for_overlap)
            row["n_overlap_reference"] = inter
            row["jaccard_vs_reference"] = inter / union if union else np.nan
            row["frac_recovered_in_reference"] = inter / len(rec_set)
        else:
            row["n_overlap_reference"] = np.nan
            row["jaccard_vs_reference"] = np.nan
            row["frac_recovered_in_reference"] = np.nan
        sig_genes_out = sig_genes.assign(condition=condition, seed=seed)
    else:
        row.update(
            dict(
                n_genes_tested=np.nan,
                n_rhythmic_BH=np.nan,
                frac_rhythmic=np.nan,
                n_rhythmic_cellcycle=np.nan,
                n_overlap_reference=np.nan,
                jaccard_vs_reference=np.nan,
                frac_recovered_in_reference=np.nan,
            )
        )

    percell_out = None
    if save_cells:
        fluo = adata.obs["Nr1d1_fluo"].values.astype(float)
        mask = np.isfinite(fluo)
        percell_out = pd.DataFrame(
            dict(
                condition=condition,
                seed=seed,
                shift_h=np.nan,
                phase_h=np.asarray(phases)[mask] * rh,
                venus_log=np.log1p(fluo[mask]),
            )
        )

    te_out = td_out = None
    if save_expr and template_beta is not None and cmodel is not None:
        te_out = template_expr_rows(
            adata, phases, list(template_beta.index), condition, seed, gene_set
        )
        td_out = template_rows(cmodel, template_beta, condition, seed, gene_set)

    print(
        f"  [{condition:15s} seed={seed}] Venus R2={v_r2:.3f} "
        f"(phase {v_ph:.1f}h)  genes={row.get('n_rhythmic_BH')}"
    )
    return dict(
        row=row,
        percell=percell_out,
        sig_genes=sig_genes_out,
        template_expr=te_out,
        template=td_out,
        rec_set=rec_set,
    )


# --------------------------------------------------------------------------- #
# worker plumbing for --n-workers > 1
#
# The random_genes / phase_shuffle units are independent and each model fit only uses
# ~1.3 cores, so process-level parallelism (with torch pinned to 1 thread/worker)
# scales near-linearly on the beast's CPUs. The expensive genome fit defaults to
# n_jobs=1 inside workers to avoid the nested-parallelism oversubscription that thrashed
# the sigma_bio sims (see review/CLAUDE.md). reference runs once in the main process
# (full cores) BEFORE the pool, since it defines ref_phases + ref_set.
# --------------------------------------------------------------------------- #
_WG = {}  # per-process worker state (read-only after setup)


def _worker_init(shared):
    """Pool initializer: pin torch to 1 thread, (re)load adata, stash shared state."""
    torch.set_num_threads(1)
    adata = sc.read_h5ad(DATA_PATH)
    adata = adata[:, ~adata.var_names.duplicated()].copy()
    _WG.update(shared)
    _WG["adata"] = adata
    _WG["context"] = np.ones(adata.n_obs)


def _worker_run(job):
    """Run one (condition, seed) unit; returns compute_unit's dict. Reads _WG."""
    g = _WG
    cond, seed = job
    if cond == "random_genes":
        rng = np.random.default_rng(3000 + seed)
        beta = random_gene_template(g["params_g"], g["candidate_genes"], rng, g["n_rand"])
        torch.manual_seed(7000 + seed)
        phases, cmodel = fit_one(
            g["adata"], beta, g["counts"], g["context"],
            fix_phase=False, k_beta=g["k_beta"], n_epochs=g["n_epochs"],
            device=g["device"],
        )
        # template expression: every seed under --expr-all-seeds (I/O only, no extra
        # compute -- the fits happen regardless), else just the designated --expr-seed.
        # The per-cell Venus rows stay pinned to --expr-seed either way.
        save_expr = g["expr_all_seeds"] or (seed == g["expr_seed"])
        return compute_unit(
            g["adata"], phases, condition=cond, seed=seed, fix_phase=False,
            k_beta=g["k_beta"], n_epochs=g["n_epochs"],
            do_genome=(seed < g["genome_seeds"]),
            save_cells=(seed == g["expr_seed"]),
            ref_phases=g["ref_phases"], ref_set=g["ref_set"],
            n_jobs_genome=g["n_jobs_genome"], cmodel=cmodel,
            template_beta=(beta if save_expr else None),
            gene_set=("random" if save_expr else None), save_expr=save_expr,
            bh_alpha=g["bh_alpha"], amp_thr=g["amp_thr"],
        )
    # phase_shuffle: shuffle reference per-cell phases, NO model fit
    rng = np.random.default_rng(5000 + seed)
    phases = rng.permutation(g["ref_phases"])
    return compute_unit(
        g["adata"], phases, condition="phase_shuffle", seed=seed, fix_phase=False,
        k_beta=None, n_epochs=g["n_epochs"], do_genome=(seed < g["genome_seeds"]),
        save_cells=(seed == 0), ref_phases=g["ref_phases"], ref_set=g["ref_set"],
        n_jobs_genome=g["n_jobs_genome"], bh_alpha=g["bh_alpha"], amp_thr=g["amp_thr"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda|mps")
    ap.add_argument("--n-epochs", type=int, default=1200, help="production used 1200")
    ap.add_argument(
        "--k-beta",
        type=float,
        default=DEFAULT_KBETA,
        help="soft Von-Mises phi_g prior strength for reference + random_genes "
        "(repo default 2.0)",
    )
    ap.add_argument(
        "--n-random-genes",
        type=int,
        default=-1,
        help="random NON-clock genes for the random-gene axis; "
        "<=0 matches the clock-template size (fair, count-matched)",
    )
    ap.add_argument(
        "--n-random-seeds",
        type=int,
        default=20,
        help="random-gene replicates (each a fresh gene draw + phases)",
    )
    ap.add_argument(
        "--expr-seed",
        type=int,
        default=0,
        help="which random_genes seed gets its per-cell Venus rows saved, and (unless "
        "--expr-all-seeds) its template-gene expression (the R2-4 artifact)",
    )
    ap.add_argument(
        "--expr-all-seeds",
        action="store_true",
        help="save template-gene expression for EVERY random_genes seed, not just "
        "--expr-seed. Adds no compute (the fits run anyway), only I/O -- it is what "
        "lets the amplitude / pseudo-R2 panels pool the full null instead of one draw.",
    )
    ap.add_argument(
        "--n-shuffle",
        type=int,
        default=20,
        help="phase-shuffle (statistical-floor) replicates",
    )
    ap.add_argument(
        "--min-cells-random",
        type=int,
        default=50,
        help="min cells expressing a gene to enter the random-gene pool",
    )
    ap.add_argument(
        "--genome-seeds",
        type=int,
        default=3,
        help="how many random_genes / phase_shuffle seeds also get the (expensive) "
        "genome-wide recovery; the cheap Venus R^2 is always computed for all seeds",
    )
    ap.add_argument("--bh-alpha", type=float, default=0.05)
    ap.add_argument("--amp-thr", type=float, default=0.8)
    ap.add_argument(
        "--n-workers",
        type=int,
        default=1,
        help="parallel worker processes for the random_genes + phase_shuffle units. "
        "1 (default) = sequential, identical to before. >1 fans the independent units "
        "out across processes (torch pinned to 1 thread/worker). reference always runs "
        "first in the main process.",
    )
    ap.add_argument(
        "--genome-n-jobs",
        type=int,
        default=None,
        help="joblib n_jobs for the genome-wide NB fit. Default: -1 (all cores) when "
        "sequential, 1 when --n-workers>1 (avoids nested-parallelism oversubscription). "
        "Override only if you know the core budget.",
    )
    ap.add_argument(
        "--out", default=os.path.join(RESULTS_DIR, "flash_phig_nulls.csv")
    )
    ap.add_argument(
        "--percell-out",
        default=os.path.join(RESULTS_DIR, "flash_phig_nulls_percell.csv"),
    )
    ap.add_argument(
        "--template-expr-out",
        default=os.path.join(
            RESULTS_DIR, "flash_phig_nulls_template_expr.csv"
        ),
    )
    ap.add_argument(
        "--template-out",
        default=os.path.join(RESULTS_DIR, "flash_phig_nulls_template.csv"),
    )
    args = ap.parse_args()

    device = pick_device(args.device)
    print(f"device = {device}")

    # --- load FLASH-seq data + Clock-Reference template (run_new.ipynb cells 2,12,14) ---
    adata = sc.read_h5ad(DATA_PATH)
    adata = adata[:, ~adata.var_names.duplicated()].copy()
    counts = np.asarray(adata.X.sum(1)).squeeze()  # read_counts (run_new cell 14)
    context = np.ones(adata.n_obs)

    params_g = sr.Beta(CCG_PATH)
    params_g = params_g[~params_g.index.str.startswith("mt-")]
    genes = np.intersect1d(adata.var_names, params_g.index)
    params_g = params_g.loc[genes]
    print(
        f"adata: {adata.n_obs} cells x {adata.n_vars} genes; "
        f"Clock-Reference template: {len(genes)} genes"
    )

    fluo_n = int(np.isfinite(adata.obs["Nr1d1_fluo"].values.astype(float)).sum())
    print(f"cells with Venus fluorescence: {fluo_n}")

    # --- non-clock, sufficiently-expressed gene pool for the random-gene null ---
    sl = adata.layers["s_log"]
    expr_cells = np.asarray((sl > 0).sum(0)).ravel()
    expressed = np.asarray(adata.var_names)[expr_cells >= args.min_cells_random]
    candidate_genes = np.setdiff1d(expressed, np.asarray(params_g.index))
    n_rand = args.n_random_genes if args.n_random_genes > 0 else len(params_g)
    print(
        f"random-gene pool: {len(candidate_genes)} non-clock genes "
        f"expressed in >= {args.min_cells_random} cells; drawing {n_rand}/draw"
    )

    rows = []
    percell = []
    gene_rows = []  # long-format recovered-gene identities (per genome fit)
    template_expr = []  # per-cell template-gene expression + phase (R2-4 artifact)
    template_defs = []  # template gene list: imposed vs refit phase

    n_workers = max(1, args.n_workers)
    if args.genome_n_jobs is not None:
        genome_n_jobs = args.genome_n_jobs
    else:
        genome_n_jobs = -1 if n_workers == 1 else 1

    # ===================================================================== #
    # THREE CONDITIONS under the production soft prior (fix_phase=False, k_beta=2):
    #   reference     -- correct clock template; defines ref_phases + ref_set + baseline
    #   random_genes  -- random NON-clock template (the R2-4 "wrong axis"); N seeds
    #   phase_shuffle -- shuffle reference per-cell phases, NO inference; the FP floor
    # ===================================================================== #

    # 1) reference -- runs FIRST in the main process (full cores), since it defines
    #    ref_phases (for phase_shuffle + circ_corr_to_ref) and the recovered-gene set.
    print(f"\n[reference] fix_phase=False, k_beta={args.k_beta}, clock template")
    torch.manual_seed(7000)  # seed=0 for the reference unit; see _worker_run
    ref_phases, ref_cmodel = fit_one(
        adata, params_g, counts, context,
        fix_phase=False, k_beta=args.k_beta, n_epochs=args.n_epochs, device=device,
    )
    res_ref = compute_unit(
        adata, ref_phases, condition="reference", seed=0, fix_phase=False,
        k_beta=args.k_beta, n_epochs=args.n_epochs, do_genome=True, save_cells=True,
        ref_phases=ref_phases, ref_set=None, n_jobs_genome=-1, cmodel=ref_cmodel,
        template_beta=params_g, gene_set="clock", save_expr=True,
        bh_alpha=args.bh_alpha, amp_thr=args.amp_thr,
    )
    ref_set = res_ref["rec_set"]

    # 2+3) random_genes (N seeds) + phase_shuffle (N seeds) -- INDEPENDENT units.
    #      Each random_genes unit is a full inference; phase_shuffle units do no
    #      inference. Fan them out across --n-workers processes (or run sequentially).
    jobs = [("random_genes", s) for s in range(args.n_random_seeds)]
    jobs += [("phase_shuffle", s) for s in range(args.n_shuffle)]

    shared = dict(
        params_g=params_g, candidate_genes=candidate_genes, counts=counts,
        ref_phases=ref_phases, ref_set=ref_set, n_rand=n_rand, k_beta=args.k_beta,
        n_epochs=args.n_epochs, genome_seeds=args.genome_seeds,
        expr_seed=args.expr_seed, expr_all_seeds=args.expr_all_seeds,
        bh_alpha=args.bh_alpha, amp_thr=args.amp_thr,
        n_jobs_genome=genome_n_jobs, device=str(device),
    )

    n_workers = min(n_workers, max(1, len(jobs)))
    if n_workers == 1:
        print(f"\nrunning {len(jobs)} units sequentially (genome n_jobs={genome_n_jobs})")
        _WG.clear()
        _WG.update(shared)
        _WG["adata"] = adata
        _WG["context"] = context
        unit_results = [_worker_run(job) for job in jobs]
    else:
        print(
            f"\nrunning {len(jobs)} units across {n_workers} workers "
            f"(torch=1 thread/worker, genome n_jobs={genome_n_jobs})"
        )
        # spawn (not fork) is robust with torch + reloads adata fresh per worker
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_workers, mp_context=ctx,
            initializer=_worker_init, initargs=(shared,),
        ) as ex:
            unit_results = list(ex.map(_worker_run, jobs))

    # --- accumulate (reference + all units) ----------------------------------
    for res in [res_ref] + unit_results:
        rows.append(res["row"])
        if res["percell"] is not None:
            percell.append(res["percell"])
        if res["sig_genes"] is not None:
            gene_rows.append(res["sig_genes"])
        if res["template_expr"] is not None:
            template_expr.append(res["template_expr"])
        if res["template"] is not None:
            template_defs.append(res["template"])

    # --- write ---------------------------------------------------------------
    df = pd.DataFrame(rows).sort_values(["condition", "seed"]).reset_index(drop=True)
    save_result(df, os.path.abspath(args.out))
    print(f"\nwrote {os.path.abspath(args.out)}  ({len(df)} rows)")

    if percell:
        pc = pd.concat(percell, ignore_index=True)
        save_result(pc, os.path.abspath(args.percell_out))
        print(f"wrote {os.path.abspath(args.percell_out)}  ({len(pc)} rows)")

    if gene_rows:
        gdf = pd.concat(gene_rows, ignore_index=True)
        genes_out = os.path.join(os.path.dirname(os.path.abspath(args.out)),
                                 "flash_phig_nulls_genes.csv")
        save_result(gdf, genes_out)
        print(f"wrote {genes_out}  ({len(gdf)} rows)")

    if template_expr:
        te = pd.concat(template_expr, ignore_index=True)
        save_result(te, os.path.abspath(args.template_expr_out))
        print(f"wrote {os.path.abspath(args.template_expr_out)}  ({len(te)} rows)")

    if template_defs:
        td = pd.concat(template_defs, ignore_index=True)
        save_result(td, os.path.abspath(args.template_out))
        print(f"wrote {os.path.abspath(args.template_out)}  ({len(td)} rows)")

    # --- which-genes summary: overlap of each genome fit with the reference set --
    gcols = ["condition", "seed", "n_rhythmic_BH", "n_rhythmic_cellcycle",
             "n_overlap_reference", "jaccard_vs_reference", "frac_recovered_in_reference"]
    have = [c for c in gcols if c in df.columns]
    gsum = df[df["n_rhythmic_BH"].notna()][have]
    if not gsum.empty:
        print("\n=== WHICH genes recovered — overlap with the reference set ===")
        print(gsum.to_string(index=False))

    # --- console summary -----------------------------------------------------
    print("\n=== Venus protein R^2 by condition ===")
    for cond, g in df.groupby("condition"):
        print(
            f"  {cond:15s} n={len(g):2d}  "
            f"Venus R2 = {g['venus_r2'].mean():.3f} +/- {g['venus_r2'].std():.3f}  "
            f"(min {g['venus_r2'].min():.3f}, max {g['venus_r2'].max():.3f})"
        )


if __name__ == "__main__":
    main()
