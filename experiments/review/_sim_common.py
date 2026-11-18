"""
Shared helpers for the rebuttal simulations on the fixed-acrophase (phi_g) constraint
(reviewer point #2). See review/CLAUDE.md and the Obsidian note
WORK/⏰ scRITMO/Review/claude/2_phi_g.md.

Generation + inference live in experiments/review/ (outputs in results/review/);
plotting is done in marimo notebooks in review/nb/.
"""

import os
import numpy as np
import pandas as pd
import torch

import scritmo as sr
from scritmo import rh  # 24 / (2*pi), radians -> hours
from scritmo.circular.von_mises import kappa2circular_std

# Confirmed Clock-Reference parameter file (15 core clock genes, Zhang 2014 consensus).
# Machine-aware -- resolved by review/scripts/paths.py (beast vs mac).
from paths import CCG_PATH

# Dispersion used for both generation and inference (csv `disp` ~ 0.071).
DEFAULT_DISP = 0.071


def pick_device(arg: str = "cpu") -> str:
    """Resolve a torch device string. 'auto' -> cuda/mps/cpu. MPS works on the
    `review-gpu` branch (nmp() fixed); needs KMP_DUPLICATE_LIB_OK=TRUE in the xatlas env.
    Note: for these tiny models CPU is often as fast or faster than MPS -- benchmark first.
    """
    if arg != "auto":
        return arg
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_true_beta(path: str = CCG_PATH) -> sr.Beta:
    """Load the true Clock-Reference Beta (cols a_0,a_1,b_1,phase,amp,disp)."""
    return sr.Beta(path)


def perturb_phase(beta: sr.Beta, k_noise, subset_genes=None, rng=None) -> sr.Beta:
    """Return a NEW Beta whose `phase` column is perturbed by VonMises(0, k_noise).

    The inference model reads phi_g from the `phase` column (context_model L144) and
    never recomputes it from a_1/b_1, so perturbing `phase` alone is sufficient and
    correct. Do NOT call get_amp(inplace=True) on the result -- it would re-derive
    `phase` from the untouched a_1/b_1 and silently erase the perturbation.

    k_noise = np.inf  -> zero perturbation (the unperturbed sigma_tech baseline).
    subset_genes      -> perturb only those genes (partial clock-output rewiring).
    """
    b = beta.copy()
    if rng is None:
        rng = np.random.default_rng()
    genes = b.index.values if subset_genes is None else np.asarray(subset_genes)
    if np.isfinite(k_noise):
        delta = rng.vonmises(0.0, float(k_noise), size=len(genes))
    else:
        delta = np.zeros(len(genes))
    new_phase = b["phase"].copy()
    new_phase.loc[genes] = (new_phase.loc[genes].values + delta) % (2 * np.pi)
    b["phase"] = new_phase
    return b


def sigma_phi_hours(k_noise) -> float:
    """Exact template-misspecification level (circular std of the VonMises noise) in
    hours, via the Bessel formula. k_noise=inf -> 0."""
    if not np.isfinite(k_noise):
        return 0.0
    return float(kappa2circular_std(float(k_noise)) * rh)


# NOTE: infer_fixed_template() and per_population_cstd() were REMOVED 2026-06-11 -- they
# hand-rolled inference + the per-population sigma_data estimator, bypassing the canonical
# workflow (warmup_and_train -> ContextModel.estimate_phase_desynchrony). See review/CLAUDE.md
# "Core principle". Do NOT reintroduce them: wrap simulated counts via build_sim_adata() and
# run the canonical pipeline instead.


def population_means_hours(n_pop: int) -> dict:
    """True population mean phases (hours), matching simulate_data's linspace layout."""
    means = np.linspace(0, 2 * np.pi, n_pop + 1)[:-1] * rh
    return {str(i): float(m) for i, m in enumerate(means)}


def sim_counts_vec(n_cells, seq_depth):
    """The ONE genome-wide size-factor vector every sim driver should pass to BOTH
    `warmup_and_train(counts=...)` and `estimate_phase_desynchrony(library_size_vec=...)`.

    The size factor must be the genome wide depth, never the sum over the simulated genes.
    Neither function reads `adata.obs["counts"]` automatically -- each has its own
    `None` fallback that sums the AnnData's gene layer, which is silently wrong for a
    subset-of-genome (e.g. 15-clock-gene) simulation: `a_0` was calibrated against the
    true genome-wide depth, not the tiny sum of a handful of genes. Always pass this
    vector explicitly at every call site that consumes a counts/library-size argument;
    do not rely on the `None` default, and do not rely on `adata.obs["counts"]` being
    read implicitly -- it never is.
    """
    return np.full(int(n_cells), float(seq_depth), dtype=np.float32)


def build_sim_adata(data_c, phi_sim, population, gene_names, n_pop, seq_depth, context="sim"):
    """Wrap one simulated condition's counts into an AnnData the canonical scRITMO
    ContextModel pipeline (`warmup_and_train` / `estimate_phase_desynchrony`) accepts.

    This is the AnnData wrapper review/CLAUDE.md mandates: the desync/training methods
    take an AnnData + a fitted cmodel, NOT raw simulate_data tensors. Mirrors the
    wrapper validated in run_disease_disentangle.py so both sims share one mapping.

    `data_c` is [n_theta, n_cells, n_genes]; the cell x gene slice `data_c[0]` is the
    generated count matrix (the n_theta axis is the posterior grid, not extra cells).
    Mapping:
      populations            -> obs['sample_name']  (the desynchrony grouping unit)
      population mean phase   -> obs['ZTmod']        (ext time, hours)
      phi_sim                 -> obs['true_phase']   (ext_phase)
      context                 -> obs['context']      (single condition label)
    The 'spliced' layer carries the per-gene counts (NOT the size factor -- see
    `sim_counts_vec`, and pass its output explicitly at every `warmup_and_train`/
    `estimate_phase_desynchrony` call site; `adata.obs["counts"]` set below is for
    convenience/inspection only, it is not read automatically by either function).
    """
    import scanpy as sc  # local import: keeps scanpy optional for base-env analysis helpers

    X = data_c[0].cpu().numpy()
    adata = sc.AnnData(X)
    adata.var_names = list(gene_names)
    adata.layers["spliced"] = X.copy()
    pop = np.asarray(population).astype(str)
    pop_mean_h = population_means_hours(n_pop)
    adata.obs["true_phase"] = (
        phi_sim.cpu().numpy()
        if hasattr(phi_sim, "cpu")
        else np.asarray(phi_sim, dtype=float)
    )
    adata.obs["sample_name"] = pop
    adata.obs["ZTmod"] = np.array([pop_mean_h[p] for p in pop], dtype=float)
    adata.obs["context"] = str(context)
    adata.obs["counts"] = sim_counts_vec(adata.n_obs, seq_depth)
    return adata


def save_result(df: pd.DataFrame, path: str) -> str:
    """Write a tidy long-form dataframe. Uses CSV (no parquet engine in this env);
    if a .parquet path is given it is redirected to .csv."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not path.endswith(".csv"):
        path = os.path.splitext(path)[0] + ".csv"
    df.to_csv(path, index=False)
    return path
