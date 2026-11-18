"""
Workstream (3) / R1-1 -- the disentangling demo (in-silico stand-in for R1-1b).

The reviewer's core worry: with a FIXED healthy phi_g template, an inferred sigma_bio conflates
(1) genuine cellular desynchrony with (2) deviation of the local rhythmic program from the
reference -- chronodisruption / template "distortion". We show that running in REFIT mode separates
the two.

==============================================================================================
USES THE scRITMO ContextModel PIPELINE END-TO-END -- no hand-rolled estimation (see review/CLAUDE.md
"Core principle"). For each condition we wrap the simulated counts into an AnnData and run:
    cr.warmup_and_train(adata, params_g=reference, fix_phase=...)   # build + train ContextModel
    cmodel.estimate_phase_desynchrony(adata, ext_phase=phi_sim, ...) # Data/Technical/Bio_cSTD
The technical (sigma_tech) twin is simulated by scRITMO FROM THE MODEL'S OWN FITTED PARAMETERS
(simulate_cell_populations, kappa=inf, matched library sizes), so it is automatically matched to the
distorted expression program -- no manual per-condition twin bookkeeping.
==============================================================================================

THE PERTURBATION IS A DISTORTION, NOT A COHERENT SHIFT.
We add isotropic Gaussian noise to EVERY gene's harmonic coefficients:
    a_1 += N(0, rho),   b_1 += N(0, rho)
(rho, not sigma -- to avoid confusion with sigma_bio / sigma_tech / sigma_data). Because acrophase
~ atan2(b_1, a_1), a fixed rho wobbles LOW-amplitude genes far more than high-amplitude ones
(dphi ~ rho / amp). Three levels: rho = 0.0 (none) | 0.1 (mild) | 0.5 (strong). The distortion MUST
be applied to a_1/b_1 -- generate_nb_data synthesises counts from a_1/b_1 only, never `phase`.

Conditions = distortion rho in {0.0, 0.1, 0.5} CROSSED WITH desync in {low, high} (population_kappa).
The distortion realisation is drawn ONCE per (replicate, rho) and shared across the two desync
levels, so low/high desync see the SAME distorted template (clean 2-way).

Each condition is inferred TWO ways (same counts):
  * fixed  : phi_g FIXED at the healthy reference (kill_amps -> amplitude still refit from data).
             Apparent Bio_cSTD conflates desync + distortion; no distortion readout.
  * refit  : phi_g trainable from the healthy reference init (k_beta default None = no prior; the
             gauge is pinned post-hoc by optimal_shift, not a prior). Readouts:
               - dev_refit_ref   : aligned mean per-gene |phi_refit - phi_reference| -> TRACKS the
                                   imposed distortion (compare to realized_dist_mean_h).
               - dev_refit_truth : aligned mean per-gene |phi_refit - phi_true_distorted| -> SMALL
                                   (refit recovered the distorted template).
               - residual Bio_cSTD -> the genuine desync.

adata mapping: 6 simulated populations -> sample_name (the desync grouping unit); population mean
phase -> ZTmod (ext time); condition -> context; phi_sim -> true_phase (ext_phase).

Usage (smoke):
  python run_disease_disentangle.py --distortion-rhos "0.0,0.5" --replicates 1 --n-epochs 40 \
      --n-cells 1200 --n-sim-runs 2 --desync-levels low --out ../results/_smoke_disease.csv
Usage (full):
  python run_disease_disentangle.py     # (run on a GPU box; this is the heavy scRITMO pipeline)
"""

import argparse
import pickle

import numpy as np
import pandas as pd
import scanpy as sc
import torch

from _sim_common import (
    DEFAULT_DISP,
    load_true_beta,
    population_means_hours,
    pick_device,
    save_result,
)
import scritmo as sr
from scritmo import rh
from scritmo.circular.von_mises import kappa2circular_std
from scritmo.circular.align import optimal_shift
from scritmo.ml import warmup_and_train
from scritmo.ml.simulations import simulations
from paths import PARAMS_ORG


def distorted_template(beta_true, rho, rng):
    """Copy beta and add isotropic Gaussian noise N(0, rho) to a_1 AND b_1 of ALL genes (the
    'distortion'), then resync phase/amp from the perturbed coefficients.

    Applied in CARTESIAN (a_1, b_1) form because generation (`generate_nb_data`) reads ONLY a_1/b_1,
    never the `phase` column. rho=0 -> unchanged copy."""
    b = beta_true.copy()
    if rho and rho > 0:
        n = b.shape[0]
        b["a_1"] = b["a_1"].values + rng.normal(0.0, rho, size=n)
        b["b_1"] = b["b_1"].values + rng.normal(0.0, rho, size=n)
        b.get_amp(inplace=True)  # resync phase/amp from the distorted a_1/b_1
    return b


_ORGAN_PARAMS = None  # lazy-loaded cache of params_org.pkl (12 Zhang organs -> per-gene Fourier fit)


def organ_template(beta_true, organ_name):
    """Copy beta but replace a_0/a_1/b_1 with the REAL fitted Fourier coefficients of one Zhang
    bulk organ (params_org.pkl: cols a_g/b_g/m_g = a_1/b_1/a_0), then resync phase/amp.

    Unlike distorted_template's synthetic Gaussian noise, this is an actual measured biological
    template (own amplitude AND phase, not just phase) -- the 'real perturbation' Cedric/R1.1
    asked for, standing in for a known chronodisrupted/tissue-specific rhythmic program. Any CCG
    gene the organ fit doesn't cover falls back to the reference coefficients (none of
    liver/aorta/cerebellum/whiteadipose are missing any of the 15 genes, checked 2026-08-07).
    """
    global _ORGAN_PARAMS
    if _ORGAN_PARAMS is None:
        with open(PARAMS_ORG, "rb") as f:
            _ORGAN_PARAMS = pickle.load(f)
    df = _ORGAN_PARAMS[organ_name]
    have = [g for g in beta_true.index if g in df.index]
    b = beta_true.copy()
    b.loc[have, "a_1"] = df.loc[have, "a_g"].values
    b.loc[have, "b_1"] = df.loc[have, "b_g"].values
    b.loc[have, "a_0"] = df.loc[have, "m_g"].values
    b.get_amp(inplace=True)  # resync phase/amp from the organ's real coefficients
    return b


def beta_snapshot_rows(cmodel, gen_template, cond, mode, kb, rep, seed):
    """Per-gene fitted vs TRUE-generating params for this one fit (a_0/mesor, phase, amp) --
    persisted so downstream analysis can compute mesor error / amplitude-weighted acrophase
    error without re-fitting. `gen_template` is the actual generating Beta for this condition
    (distorted_template or organ_template output), NOT the reference -- so *_true columns are
    the ground truth the model was trying to recover, at every k_beta/mode."""
    pdf = cmodel.get_parameter_dataframe()
    rows = []
    for gene in pdf.index:
        rows.append(
            dict(
                condition=cond,
                inference_mode=mode,
                k_beta=(np.nan if kb is None else kb),
                replicate=rep,
                seed=seed,
                gene=gene,
                a0_hat=float(pdf.loc[gene, "a_0"]),
                phase_hat=float(pdf.loc[gene, "phase"]),
                amp_hat=float(pdf.loc[gene, "amp"]),
                a0_true=float(gen_template.loc[gene, "a_0"]),
                phase_true=float(gen_template.loc[gene, "phase"]),
                amp_true=float(gen_template.loc[gene, "amp"]),
            )
        )
    return rows


def aligned_pergene_dev_h(phi, phi_ref):
    """Per-gene deviation (h) of phi from phi_ref AFTER the optimal global rotation+flip alignment
    (so we read the local program, not the global gauge). Uses scritmo.optimal_shift."""
    phi_aligned, _ = optimal_shift(
        np.asarray(phi), np.asarray(phi_ref), allow_flip=True, verbose=False
    )
    return (
        sr.circular_deviation(phi_aligned, np.asarray(phi_ref), period=2 * np.pi) * rh
    )


def build_sim_adata(
    data_c, phi_sim, population, gene_names, condition, n_pop, seq_depth
):
    """Wrap one simulated condition's counts into an AnnData the scRITMO ContextModel pipeline
    accepts. data_c is [n_theta, n_cells, n_genes]; we take the (theta-invariant) cell x gene
    slice. Populations -> sample_name (desync grouping); population mean phase -> ZTmod;
    condition -> context; phi_sim -> true_phase.

    obs['counts'] is set to the GENOME-WIDE seq_depth, NOT X.sum(1) (the sum over only the ~15
    modeled genes, which is tiny and phase-dependent) -- see review/CLAUDE.md's root-level
    "RECURRENT BUG" note (twin/GLM library size must be genome-wide for a subset-of-genome
    model). This is only the obs column; fit_cmodel separately passes the same constant via
    warmup_and_train(counts=...) so cmodel.counts (the GLM-warmup AND twin-simulation offset)
    is correct too -- both were defaulting to the wrong X.sum(1) via assemble_mp's counts=None
    fallback before this fix (found 2026-08-07 while checking a0_hat vs a0_true mesor error).
    """
    X = data_c[0].cpu().numpy()
    adata = sc.AnnData(X)
    adata.var_names = list(gene_names)
    adata.layers["spliced"] = (
        X.copy()
    )  # simulate_cell_populations reads library sizes from here
    pop = np.asarray(population).astype(str)
    pop_mean_h = population_means_hours(n_pop)
    adata.obs["true_phase"] = (
        phi_sim.cpu().numpy()
        if hasattr(phi_sim, "cpu")
        else np.asarray(phi_sim, dtype=float)
    )
    adata.obs["sample_name"] = pop
    adata.obs["ZTmod"] = np.array([pop_mean_h[p] for p in pop], dtype=float)
    adata.obs["context"] = str(condition)
    adata.obs["counts"] = np.full(X.shape[0], float(seq_depth))
    return adata


def fit_cmodel(
    adata,
    params_g,
    fix_phase,
    k_beta,
    n_epochs,
    batch_size,
    n_theta,
    dispersion,
    seq_depth,
    device,
    kill_amps=True,
    fix_disp_val="gene",
):
    """Build + train a ContextModel from the adata via the canonical warmup_and_train.
    kill_amps=True -> amplitude relearned from data (phase preserved: kill_amps scales a_1,b_1 by a
    positive eps, so the acrophase angle is unchanged).

    fix_disp_val="gene" (default, matches the canonical `mammal_separate.py`) -> per-gene
    TRAINABLE dispersion. Pass fix_disp_val="scalar" for the earlier behavior this driver used:
    a single scalar dispersion, frozen (not trained) at float(dispersion) -- an oracle match to
    generation (generate_nb_data uses one shared scalar for every gene, simulations.py:494), but
    not what any real-data analysis in this repo does, so kept only as a diagnostic option.

    counts=<constant seq_depth array> is passed explicitly -- otherwise assemble_mp's counts=None
    fallback uses adata.layers['spliced'].sum(1), i.e. the sum over ONLY the ~15 modeled genes
    (a few counts/cell), not the true genome-wide depth. That mis-scales BOTH the a_0 GLM-warmup
    offset (a_0 comes out ~7 log-units off from the true generating a_0 -- a roughly-constant
    shift, harmless for phase, but makes any mesor-recovery-error number meaningless) AND
    cmodel.counts, which the technical twin in estimate_phase_desynchrony uses for its own
    matched-library-size simulation (the exact failure mode review/CLAUDE.md's root "RECURRENT
    BUG" note describes for subset-of-genome sims)."""
    context = adata.obs["context"].values
    counts = np.full(adata.n_obs, float(seq_depth), dtype=np.float32)
    if fix_disp_val == "scalar":
        fix_disp_val = float(dispersion)
    cmodel, _losses, _mad = warmup_and_train(
        adata,
        params_g=params_g.copy(),
        context=context,
        context_mode="none",
        fix_phase=fix_phase,
        k_beta=k_beta,
        kill_amps=kill_amps,
        fix_disp_val=fix_disp_val,
        init_mean=True,
        counts=counts,
        n_epochs=n_epochs,
        batch_size=min(batch_size, adata.n_obs),
        n_theta=n_theta,
        n_theta_post=100,
        true_phase=adata.obs["true_phase"].values,
        device=device,
    )
    return cmodel


def run_disease(
    distortion_rhos=(0.0, 0.1, 0.5),
    organs=None,  # list of real Zhang organ names; when set, REPLACES distortion_rhos as the
    # outer sweep (real fitted template instead of synthetic Gaussian noise)
    desync_levels=("low", "high"),
    low_kappa=15.0,
    high_kappa=3.0,
    k_betas=(
        None,
    ),  # refit prior strengths to sweep in ONE invocation (None = free refit,
    # i.e. k_beta=None/no prior). `fixed` (fix_phase=True) does not depend on
    # k_beta at all -- the prior term is dead weight when phase isn't trainable
    # -- so it is fit ONCE per condition below, not once per k_beta value.
    n_epochs=300,
    batch_size=256,
    n_pop=6,
    n_cells=6000,
    seq_depth=20000,
    dispersion=DEFAULT_DISP,
    n_theta=24,
    n_sim_runs=10,
    replicates=5,
    device="cpu",
    seed0=0,
    out_path=None,
    betas_out_path=None,
    kill_amps=True,
    fix_disp_val="gene",
):
    beta_true = load_true_beta()
    ref_phase_full = beta_true["phase"]
    kappa_of = {"low": low_kappa, "high": high_kappa}

    # organ mode replaces the Gaussian-noise rho sweep with real per-organ Fourier fits.
    sweep = (
        [("organ", o) for o in organs]
        if organs
        else [("rho", r) for r in distortion_rhos]
    )

    rows = []
    beta_rows = []
    for rep in range(replicates):
        seed = seed0 + rep
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)

        for kind, val in sweep:
            # one distortion realisation per (rep, sweep value), shared across desync levels
            if kind == "organ":
                gen_template = organ_template(beta_true, val)
                rho, organ_label = np.nan, val
            else:
                gen_template = distorted_template(beta_true, val, rng)
                rho, organ_label = val, ""
            gen_phase_full = gen_template["phase"]
            dev_dist = (
                sr.circular_deviation(
                    gen_phase_full.values, ref_phase_full.values, period=2 * np.pi
                )
                * rh
            )
            realized_mean = float(np.mean(dev_dist))
            realized_rms = float(np.sqrt(np.mean(dev_dist**2)))

            for desync_level in desync_levels:
                kappa = kappa_of[desync_level]
                true_sbio = float(kappa2circular_std(kappa) * rh)
                cond = f"{'organ_' + organ_label if kind == 'organ' else f'rho{rho:g}'}_{desync_level}"

                # generate counts: distorted template + desync (population_kappa)
                mp0, data_c, phi_sim, population = simulations.simulate_data(
                    n_cells=n_cells,
                    seq_depth=seq_depth,
                    genes_parameters=gen_template,
                    device=device,
                    n_theta=n_theta,
                    dispersion=dispersion,
                    population_kappa=kappa,
                    n_pop=n_pop,
                )
                adata = build_sim_adata(
                    data_c, phi_sim, population, beta_true.index, cond, n_pop, seq_depth
                )
                phi_sim_np = adata.obs["true_phase"].values

                # fixed: fit ONCE (fix_phase=True -> the k_beta prior term is inert, no gradient
                # flows to a non-trainable phase, so it must not be refit per k_beta value).
                # refit: one fit per k_beta in the sweep (None = free refit / no prior).
                arms = [("fixed", True, None)] + [
                    ("refit", False, kb) for kb in k_betas
                ]
                for mode, fix_phase, kb in arms:
                    cmodel = fit_cmodel(
                        adata,
                        beta_true,
                        fix_phase,
                        kb,
                        n_epochs,
                        batch_size,
                        n_theta,
                        dispersion,
                        seq_depth,
                        device,
                        kill_amps=kill_amps,
                        fix_disp_val=fix_disp_val,
                    )

                    # canonical decomposition: Data/Technical/Bio_cSTD (twin from model's params)
                    #
                    # library_size_vec is passed explicitly -- otherwise simulate_cell_populations'
                    # library_size_vec=None fallback sums adata.layers["spliced"], i.e. the sum
                    # over ONLY the ~15 modeled genes (a few counts/cell), not the true genome-wide
                    # depth a_0 was actually fit against (see fit_cmodel's own counts= comment
                    # above -- this is the SAME "RECURRENT BUG" pattern, hitting the technical-twin
                    # simulator here instead of the GLM warmup). Without this, the twin's expected
                    # counts come out ~1000x too small, most twin cells are all-zero, and
                    # Technical_cSTD is badly under/over-estimated depending on phase -- found
                    # 2026-08-07 while chasing Bio_cSTD being ~2x true even at distortion_rho=0.
                    counts_vec = np.full(adata.n_obs, float(seq_depth))
                    df_d = cmodel.estimate_phase_desynchrony(
                        adata=adata,
                        ext_phase=phi_sim_np,
                        context_col="context",
                        sample_col="sample_name",
                        ext_time_col="ZTmod",
                        post_estimator="post_mode",
                        allow_flip=True,
                        n_sim_runs=n_sim_runs,
                        n_epochs_training=0,
                        library_size_vec=counts_vec,
                        device=device,
                    )

                    # per-gene fitted vs true params (both modes) -- for mesor/acrophase error
                    beta_rows.extend(
                        beta_snapshot_rows(
                            cmodel, gen_template, cond, mode, kb, rep, seed
                        )
                    )

                    # refit-only template-deviation readouts (vs reference, vs true distorted)
                    if mode == "refit":
                        pdf = cmodel.get_parameter_dataframe()
                        g = pdf.index
                        refit_phase = pdf["phase"].values
                        dev_ref = float(
                            np.mean(
                                aligned_pergene_dev_h(
                                    refit_phase, ref_phase_full.loc[g].values
                                )
                            )
                        )
                        dev_truth = float(
                            np.mean(
                                aligned_pergene_dev_h(
                                    refit_phase, gen_phase_full.loc[g].values
                                )
                            )
                        )
                    else:
                        dev_ref = dev_truth = np.nan

                    for _, r in df_d.iterrows():
                        rows.append(
                            dict(
                                handle="disease",
                                condition=cond,
                                distortion_rho=rho,
                                organ=organ_label,
                                desync_level=desync_level,
                                inference_mode=mode,
                                population=str(r.get("sample_name", "")),
                                true_sigma_bio_h=true_sbio,
                                realized_dist_mean_h=realized_mean,
                                realized_dist_rms_h=realized_rms,
                                Data_cSTD_h=float(r.get("Data_cSTD", np.nan)),
                                Technical_cSTD_h=float(r.get("Technical_cSTD", np.nan)),
                                Bio_cSTD_h=float(r.get("Bio_cSTD", np.nan)),
                                MAE_h=float(r.get("MAE", np.nan)),
                                dev_refit_ref_h=dev_ref,
                                dev_refit_truth_h=dev_truth,
                                k_beta=(np.nan if kb is None else kb),
                                population_kappa_gen=kappa,
                                n_epochs=n_epochs,
                                n_sim_runs=n_sim_runs,
                                seed=seed,
                                replicate=rep,
                                n_cells=n_cells,
                                seq_depth=seq_depth,
                                dispersion=dispersion,
                                n_theta=n_theta,
                            )
                        )
                    print(
                        f"[disease] rep {rep+1}/{replicates} {cond:12s} {mode:5s} "
                        f"realized_dist={realized_mean:.2f}h true_sbio={true_sbio:.2f} "
                        f"Bio_cSTD={df_d['Bio_cSTD'].mean():.2f} MAE={df_d['MAE'].mean():.2f} "
                        f"dev_ref={dev_ref:.2f} dev_truth={dev_truth:.2f}"
                    )

        if out_path is not None:
            save_result(pd.DataFrame(rows), out_path)
            print(
                f"[disease] saved {len(rows)} rows after rep {rep+1}/{replicates} -> {out_path}"
            )
        if betas_out_path is not None:
            save_result(pd.DataFrame(beta_rows), betas_out_path)
    return pd.DataFrame(rows), pd.DataFrame(beta_rows)


def parse_args():
    p = argparse.ArgumentParser(
        description="Workstream 3: disease disentangle (distortion vs desync)"
    )
    p.add_argument(
        "--distortion-rhos",
        type=str,
        default="0.0,0.1,0.5",
        help="comma list of (a,b)-plane Gaussian SDs (rho); 0=none, 0.1=mild, 0.5=strong. "
        "Ignored when --organs is set.",
    )
    p.add_argument(
        "--organs",
        type=str,
        default="",
        help="comma list of real Zhang organ names (e.g. liver,aorta,cerebellum,whiteadipose) "
        "to use as the REAL generating template (own fitted a_1,b_1,a_0 from params_org.pkl) "
        "instead of Gaussian-noise distortion. Overrides --distortion-rhos when non-empty.",
    )
    p.add_argument(
        "--desync-levels", type=str, default="low,high", help="comma list: low,high"
    )
    p.add_argument(
        "--low-kappa",
        type=float,
        default=15.0,
        help="population_kappa for low sigma_bio (~1.0 h)",
    )
    p.add_argument(
        "--high-kappa",
        type=float,
        default=3.0,
        help="population_kappa for high sigma_bio (~2.4 h)",
    )
    p.add_argument(
        "--k-betas",
        type=str,
        default="none",
        help="comma list of Von-Mises prior strengths for the REFIT arm, one fit per value "
        "in the SAME invocation (e.g. 'none,0.1,0.8,2.0'). 'none'/'free'/'' -> k_beta=None "
        "(free refit, no prior). `fixed` is fit once per condition regardless of this list.",
    )
    p.add_argument("--n-epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-pop", type=int, default=6)
    p.add_argument("--n-cells", type=int, default=6000)
    p.add_argument("--seq-depth", type=int, default=20000)
    p.add_argument("--dispersion", type=float, default=DEFAULT_DISP)
    p.add_argument("--n-theta", type=int, default=24)
    p.add_argument(
        "--n-sim-runs",
        type=int,
        default=10,
        help="technical-twin simulations per decomposition",
    )
    p.add_argument("--replicates", type=int, default=5)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--out", type=str, default="../results/disease_disentangle.csv")
    p.add_argument(
        "--no-kill-amps",
        dest="kill_amps",
        action="store_false",
        default=True,
        help="keep the reference template amplitude at init instead of zeroing it "
        "(diagnostic: isolates whether amplitude relearning drives the Bio_cSTD gap "
        "seen even at zero distortion). Default matches production (kill_amps=True).",
    )
    p.add_argument(
        "--fix-disp-val",
        type=str,
        default="gene",
        help="dispersion mode. 'gene' (default, matches the canonical mammal_separate.py): "
        "per-gene trainable dispersion. 'scalar': single scalar dispersion, frozen at the "
        "true generation value (diagnostic, this driver's earlier behavior). 'context': "
        "per-context trainable. Any other value is parsed as a fixed float.",
    )
    return p.parse_args()


def main():
    a = parse_args()
    device = pick_device(a.device)
    if a.n_cells % a.n_pop != 0:
        a.n_cells = (a.n_cells // a.n_pop) * a.n_pop
    organs = [s.strip() for s in a.organs.split(",") if s.strip()] or None
    rhos = [float(s.strip()) for s in a.distortion_rhos.split(",")]
    desync_levels = [s.strip() for s in a.desync_levels.split(",")]
    k_betas = [
        None if s.strip().lower() in ("", "none", "free") else float(s.strip())
        for s in a.k_betas.split(",")
    ]
    betas_out = (
        a.out[:-4] + "_betas.csv" if a.out.endswith(".csv") else a.out + "_betas.csv"
    )
    fix_disp_val = a.fix_disp_val
    if fix_disp_val not in ("gene", "scalar", "context"):
        fix_disp_val = float(fix_disp_val)
    df, betas_df = run_disease(
        distortion_rhos=rhos,
        organs=organs,
        desync_levels=desync_levels,
        low_kappa=a.low_kappa,
        high_kappa=a.high_kappa,
        k_betas=k_betas,
        n_epochs=a.n_epochs,
        batch_size=a.batch_size,
        n_pop=a.n_pop,
        n_cells=a.n_cells,
        seq_depth=a.seq_depth,
        dispersion=a.dispersion,
        n_theta=a.n_theta,
        n_sim_runs=a.n_sim_runs,
        replicates=a.replicates,
        device=device,
        seed0=a.seed0,
        out_path=a.out,
        betas_out_path=betas_out,
        kill_amps=a.kill_amps,
        fix_disp_val=fix_disp_val,
    )
    path = save_result(df, a.out)
    betas_path = save_result(betas_df, betas_out)
    print(f"[disease] wrote {len(df)} rows to {path}")
    print(f"[disease] wrote {len(betas_df)} per-gene rows to {betas_path}")
    g = (
        df.groupby(["condition", "inference_mode", "k_beta"], dropna=False)
        .agg(
            realized_dist=("realized_dist_mean_h", "mean"),
            true_sbio=("true_sigma_bio_h", "mean"),
            Bio_cSTD=("Bio_cSTD_h", "mean"),
            MAE=("MAE_h", "mean"),
            dev_ref=("dev_refit_ref_h", "mean"),
            dev_truth=("dev_refit_truth_h", "mean"),
        )
        .round(2)
    )
    pd.set_option("display.width", 200)
    print(g.to_string())


if __name__ == "__main__":
    main()
