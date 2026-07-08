"""sim_populations_v2_parallel.py -- parallel + seed-controlled version of sim_populations_v2.py.

Same science (retrained soft-prior σ_bio response curve, production model-twin floor), but:
  * the 44 (kappa, seq_depth) conditions are INDEPENDENT, so they run across a pool of worker
    processes (`--workers`, default 5) -- ~5x faster on the beast GPU box (cf. review/CLAUDE.md
    disease-disentangle sharding note: tiny models, ~few hundred MB each, ~5 concurrent is fine).
  * each condition gets its OWN seed (`base_seed + condition_index`), so a single bad
    optimization run (e.g. the seed-0 30k/kappa=10000 gauge miss) no longer correlates across
    conditions, and the whole grid is reproducible from one `--seed`.
  * `--seed` is pickable; if omitted a random base seed is drawn AND PRINTED so you can reproduce.

CUDA-safe parallelism: the pool uses the 'spawn' context and the main process never touches CUDA
(all GPU work happens inside workers). Writes to results/simulations/FIGURE_1_v2/ (same target as
the sequential script, so FIGURE_1_v2.py / refit_vd_comparison.py pick it up).

Example (rerun with a fresh seed, 5 workers):
    conda run -n torch python experiments/sim_populations_v2_parallel.py --seed 7 --workers 5 --device cuda
"""

import argparse
import os
import sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO

CCG_PATH = REPO + "data/params_g/ccg_zhang_context.csv"
OUT_DIR = REPO + "results/simulations/FIGURE_1_v2/"

KAPPAS = np.array([
    1.99526231, 3.34965439, 5.62341325, 9.44060876, 15.84893192, 26.6072506,
    44.66835922, 74.98942093, 125.89254118, 211.34890398, 10000.0,
])
SEQ_DEPTHS = [3000, 10000, 30000, 100000]
N_POP = 12


def _run_condition(task):
    """Worker: simulate one (kappa, seq_depth) population set, refit, decompose. Imports live
    inside so each spawned worker initialises scritmo/CUDA once and reuses it across tasks."""
    from scritmo import rh
    from scritmo.ml.simulations.pipeline import simulate_adata, infer_phases, estimate_desync
    from scritmo.ml.simulations.utils import kappa2circular_std

    kappa = task["kappa"]; depth = task["depth"]; seed = task["seed"]
    n_cells = task["n_cells"]; cfg = task["cfg"]
    true_std_h = float(kappa2circular_std(kappa) * rh)

    adata = simulate_adata(
        CCG_PATH, n_cells=n_cells, seq_depth=int(depth), dispersion=cfg["dispersion"],
        population_kappa=float(kappa), n_pop=cfg["n_pop"], device=cfg["device"], seed=seed,
    )
    res = infer_phases(
        adata, CCG_PATH, n_epochs=cfg["n_epochs"], k_beta=cfg["k_beta"],
        kill_amps=cfg["kill_amps"], n_theta_post=cfg["n_theta_post"], device=cfg["device"],
        constant_offset=True,   # fixed seq_depth offset for the data fit (subset-of-genome sim),
                                # NOT the phase-dependent realized clock library -- see docstring.
    )
    # The technical twin MUST be generated + re-inferred at the SAME fixed seq_depth. With
    # constant_offset the fitted a_0 is calibrated to seq_depth, so if the twin uses the realized
    # clock library (~3-30 counts) as its offset it generates ~0 counts -> uniform posteriors whose
    # MODES collapse to a point -> sigma_tech artificially small -> large FALSE sigma_bio at low depth
    # (verified: kappa=10000 true=0 gives Bio=3.6h on realized lib vs 0.0h on seq_depth). So pass the
    # constant seq_depth via library_size_vec. (sigma_tech_rao.py gets this for free: its twin samples
    # the library from cmodel.counts, which constant_offset already sets to seq_depth.)
    d = estimate_desync(
        res["cmodel"], adata, ext_phase=adata.obs["true_phase"].values,
        n_sim_runs=cfg["n_sim_runs"], device=cfg["device"],
        sigma_tech_method=cfg["sigma_tech_method"], rao_phase=cfg["rao_phase"],
        library_size_vec=np.full(n_cells, float(depth)),
        posterior_cell_chunk=cfg["posterior_cell_chunk"],   # cap twin posterior GPU memory
                                                            # (n_cells * n_sim_runs twin cells) so
                                                            # workers don't OOM on the 24 GB card.
    ).copy()
    d = d.rename(columns={
        "Data_cSTD": "Data_cSTD_h", "Technical_cSTD": "Technical_cSTD_h",
        "Bio_cSTD": "Bio_cSTD_h", "ext_time_hours": "external_time",
    })

    # Optional phase-resolved ("harmonic") technical floor, computed from the SAME trained cmodel
    # (inference is shared -- only the floor differs), so this is an apples-to-apples comparison at
    # ~no extra training cost. Same constant seq_depth offset (library_size_vec) as the sim twin.
    if cfg["harmonic"]:
        dh = estimate_desync(
            res["cmodel"], adata, ext_phase=adata.obs["true_phase"].values,
            n_sim_runs=1, device=cfg["device"],          # 1 grid run/point; the OLS fit denoises
            sigma_tech_method="harmonic",
            n_grid=cfg["n_grid"], n_cells_per_gridpoint=cfg["n_cells_per_gridpoint"],
            library_size_vec=np.full(n_cells, float(depth)),
            posterior_cell_chunk=cfg["posterior_cell_chunk"],
        )[["context", "sample_name", "Technical_cSTD", "Bio_cSTD"]].rename(columns={
            "Technical_cSTD": "Technical_cSTD_h_harmonic", "Bio_cSTD": "Bio_cSTD_h_harmonic",
        })
        d = d.merge(dh, on=["context", "sample_name"], how="left")

    d["kappa"] = float(kappa); d["seq_depth"] = int(depth)
    d["true_std_h"] = true_std_h; d["seed"] = int(seed)
    return d


def _aggregate(pop):
    """Variance-pool sigma_bio over populations -> per (kappa, seq_depth) response curve.

    When the harmonic floor was also computed (`Technical_cSTD_h_harmonic` present), pool it the
    SAME way and emit parallel `*_harmonic` columns so the comparison notebook can overlay both
    floors against the same true sigma_bio."""
    pop = pop.copy()
    pop["Data_var_h"] = pop["Data_cSTD_h"] ** 2
    pop["Technical_var_h"] = pop["Technical_cSTD_h"] ** 2
    agg_spec = dict(Data_var_h=("Data_var_h", "mean"),
                    Technical_var_h=("Technical_var_h", "mean"),
                    AE=("MAE", "mean"),
                    true_std_h=("true_std_h", "first"))
    has_harm = "Technical_cSTD_h_harmonic" in pop.columns
    if has_harm:
        pop["Technical_var_h_harmonic"] = pop["Technical_cSTD_h_harmonic"] ** 2
        agg_spec["Technical_var_h_harmonic"] = ("Technical_var_h_harmonic", "mean")
    agg = pop.groupby(["kappa", "seq_depth"]).agg(**agg_spec).reset_index()
    agg["Data_cSTD_h"] = np.sqrt(agg["Data_var_h"])
    agg["Technical_cSTD_h"] = np.sqrt(agg["Technical_var_h"])
    agg["Bio_cSTD_h"] = np.sqrt((agg["Data_cSTD_h"] ** 2 - agg["Technical_cSTD_h"] ** 2).clip(lower=0))
    agg["Bio_cSTD_error_h"] = np.abs(agg["Bio_cSTD_h"] - agg["true_std_h"])
    if has_harm:
        agg["Technical_cSTD_h_harmonic"] = np.sqrt(agg["Technical_var_h_harmonic"])
        agg["Bio_cSTD_h_harmonic"] = np.sqrt(
            (agg["Data_cSTD_h"] ** 2 - agg["Technical_cSTD_h_harmonic"] ** 2).clip(lower=0))
        agg["Bio_cSTD_error_h_harmonic"] = np.abs(agg["Bio_cSTD_h_harmonic"] - agg["true_std_h"])
    agg["seq_depth"] = agg["seq_depth"].astype(int)
    return agg


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kappas", type=float, nargs="+", default=list(KAPPAS))
    ap.add_argument("--seq-depths", type=int, nargs="+", default=SEQ_DEPTHS)
    ap.add_argument("--n-pop", type=int, default=N_POP)
    ap.add_argument("--n-cells-per-pop", type=int, default=1000)
    ap.add_argument("--n-epochs", type=int, default=200)
    ap.add_argument("--n-sim-runs", type=int, default=10)
    ap.add_argument("--n-theta-post", type=int, default=100)
    ap.add_argument("--posterior-cell-chunk", type=int, default=5000,
                    help="chunk size for the technical-twin posterior inference; caps GPU memory "
                         "(twin has n_cells*n_sim_runs cells) so parallel workers don't OOM.")
    ap.add_argument("--k-beta", "--k_beta", dest="k_beta", type=float, default=2.0)
    ap.add_argument("--kill-amps", "--kill_amps", dest="kill_amps",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="zero + relearn amplitudes during the refit (default; matches the "
                         "published run). With trainable phi_g (soft prior) the amplitude "
                         "shrinkage may worsen the antipodal degeneracy -- pass --no-kill-amps "
                         "to keep the template amplitudes; outputs get a '_nokillamps' suffix.")
    ap.add_argument("--dispersion", type=float, default=0.071)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--workers", type=int, default=5, help="parallel worker processes")
    ap.add_argument("--seed", type=int, default=None,
                    help="base seed (per-condition seed = base + index); random if omitted")
    ap.add_argument("--rao", action="store_true",
                    help="use the analytic Cramér–Rao technical floor (phase-stratified, R1-4) "
                         "instead of the simulation twin; writes *_rao_<phase>.csv (twin run kept)")
    ap.add_argument("--harmonic", action="store_true",
                    help="ALSO compute the phase-resolved 'harmonic' technical floor from the same "
                         "trained model (shared inference) and emit parallel *_harmonic columns; "
                         "writes *_harmonic.csv. Compare vs the single-phi simulation floor.")
    ap.add_argument("--n-grid", type=int, default=12,
                    help="(harmonic) number of common-phase grid points over [0, 2pi)")
    ap.add_argument("--n-cells-per-gridpoint", type=int, default=1000,
                    help="(harmonic) twin cells simulated per grid point")
    ap.add_argument("--rao-phase", dest="rao_phase", choices=["map", "ext_time"], default="map",
                    help="per-cell CRB phase: 'map' (phase-stratified, the fix) or 'ext_time' "
                         "(sample mean, mimics the population-level floor)")
    args = ap.parse_args()

    base_seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "little") % (2**31)
    print(f">>> base seed = {base_seed}   (rerun with --seed {base_seed} to reproduce)")

    os.makedirs(OUT_DIR, exist_ok=True)
    n_cells = args.n_cells_per_pop * args.n_pop
    cfg = dict(n_pop=args.n_pop, n_epochs=args.n_epochs, n_sim_runs=args.n_sim_runs,
               n_theta_post=args.n_theta_post, k_beta=args.k_beta, dispersion=args.dispersion,
               device=args.device, kill_amps=args.kill_amps,
               posterior_cell_chunk=args.posterior_cell_chunk,
               sigma_tech_method=("cramer_rao" if args.rao else "simulation"),
               rao_phase=args.rao_phase,
               harmonic=args.harmonic, n_grid=args.n_grid,
               n_cells_per_gridpoint=args.n_cells_per_gridpoint)
    suffix = (f"_rao_{args.rao_phase}" if args.rao else "") \
        + ("_harmonic" if args.harmonic else "") \
        + ("" if args.kill_amps else "_nokillamps")
    if args.harmonic:
        print(f">>> harmonic floor ON (n_grid={args.n_grid}, "
              f"n_cells_per_gridpoint={args.n_cells_per_gridpoint}); computed alongside the "
              f"simulation floor from the same model; outputs suffixed '{suffix}'")
    if args.rao:
        print(f">>> Cramér–Rao technical floor (rao_phase={args.rao_phase}); "
              f"outputs suffixed '{suffix}' (simulation twin run not overwritten)")
    if not args.kill_amps:
        print(f">>> kill_amps=False: keeping template amplitudes; outputs suffixed '{suffix}'")

    # build the condition list; each gets a unique, reproducible seed
    tasks = []
    for _i, kappa in enumerate(args.kappas):
        for _j, depth in enumerate(args.seq_depths):
            idx = _i * len(args.seq_depths) + _j
            tasks.append(dict(kappa=float(kappa), depth=int(depth), seed=base_seed + idx,
                              n_cells=n_cells, cfg=cfg))
    print(f">>> {len(tasks)} conditions across {args.workers} workers ...")

    ctx = mp.get_context("spawn")  # CUDA-safe; main process stays CUDA-free
    pop_rows, failures, done = [], [], 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {ex.submit(_run_condition, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                d = fut.result()
            except Exception as e:  # one bad condition shouldn't sink the grid...
                # ...but it must NOT vanish silently: record it and report loudly at the end.
                failures.append(dict(kappa=t["kappa"], depth=t["depth"], seed=t["seed"], error=repr(e)))
                print(f"  [FAIL {len(failures)}] kappa={t['kappa']:.2f} depth={t['depth']} "
                      f"seed={t['seed']} : {e}")
                continue
            pop_rows.append(d)
            done += 1
            _bio = np.sqrt(max(np.nanmean(d["Data_cSTD_h"] ** 2)
                               - np.nanmean(d["Technical_cSTD_h"] ** 2), 0.0))
            print(f"  [{done:>2}/{len(tasks)}] kappa={t['kappa']:>9.2f} depth={t['depth']:>7}  "
                  f"true={d['true_std_h'].iloc[0]:.2f}h  Bio={_bio:.2f}h")
            # incremental save (order-independent; final file is identical once all complete)
            pd.concat(pop_rows, ignore_index=True).to_csv(
                OUT_DIR + f"pop_result{suffix}.csv", index=False)

    # --- LOUD completeness report: never let dropped conditions hide in a partial grid ---
    n_ok, n_total = len(pop_rows), len(tasks)
    if failures:
        print("\n" + "=" * 70)
        print(f"  ⚠⚠  INCOMPLETE GRID: {len(failures)}/{n_total} conditions FAILED and were "
              f"dropped from the output.")
        print("      (panels will be MISSING these scatter points until you backfill them)")
        fail_df = pd.DataFrame(failures).sort_values(["kappa", "depth"])
        print(fail_df.to_string(index=False))
        print(f"\n      Re-run just these with, e.g.:")
        for _, r in fail_df.iterrows():
            print(f"        ... --kappas {r['kappa']:.8g} --seq-depths {int(r['depth'])} "
                  f"--seed {int(r['seed'])} --workers 1")
        print("=" * 70 + "\n")
    if n_ok != n_total:
        print(f"  ⚠  WROTE {n_ok}/{n_total} conditions -- grid is NOT complete.\n")
    else:
        print(f"  ✓  All {n_total} conditions succeeded.\n")

    if not pop_rows:
        print("  ✗  ALL conditions failed -- nothing written. Aborting.")
        sys.exit(1)

    pop = pd.concat(pop_rows, ignore_index=True)
    agg = _aggregate(pop)
    agg.to_csv(OUT_DIR + f"response_curve_new{suffix}.csv", index=False)

    # flag any residual sigma_bio=0 anomaly (a bad fit shows up as Bio>0.5h at kappa=10000)
    bad = agg[(agg["kappa"] == 10000.0) & (agg["Bio_cSTD_h"] > 0.5)]
    if len(bad):
        print("\n  ⚠ residual kappa=10000 (true sigma_bio=0) cells with Bio>0.5h "
              "(possible bad fit -- consider another --seed):")
        print(bad[["seq_depth", "Bio_cSTD_h"]].round(3).to_string(index=False))

    print(f"\n SUCCESS (seed {base_seed}) -> {OUT_DIR}response_curve_new{suffix}.csv (rows={agg.shape[0]})"
          f"\n                         -> {OUT_DIR}pop_result{suffix}.csv (rows={pop.shape[0]})\n")


if __name__ == "__main__":
    main()
