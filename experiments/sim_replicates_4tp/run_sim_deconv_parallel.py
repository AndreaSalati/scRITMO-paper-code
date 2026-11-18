# COPY of review2/scripts/run_sim_deconv_parallel.py, kept here for the final sync to scRITMO-paper-code.
# Supplementary Figure S1H (few vs many samples at 4 timepoints, R2.4). Results go to
# results/simulations/replicates_4tp/ (the review2/results copy is the original run, not re-run).
# Only the output folder (RESULTS2) was changed.
"""
Parallel runner for run_sim_deconv.py (the driver itself is unchanged).

One shard = one (setting, replicate) pair = ONE fit + the shared sigma=0 grid + the two
estimators (twin, deconv_vector) that reuse them -- the smallest atom,
because all estimators must see the same fit and the same grid.

Every shard writes <prefix>_s<sid>_r<rep>_{shell1,shell2,grid,fourier}.csv + a .log; at the
end they are concatenated to <prefix>_{shell1,shell2,grid,fourier}.csv.

Usage:
  conda run -n torch python run_sim_deconv_parallel.py --replicates 5 --max-workers 8
  ... --skip-existing          # resume a killed sweep
  # any other flag (--n-epochs, --n-sim-runs, ...) is forwarded verbatim to every shard
"""

import argparse
import os
import subprocess
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.join(HERE, "run_sim_deconv.py")
REVIEW_SCRIPTS = os.path.join(os.path.dirname(HERE), "review")  # experiments/review
sys.path.insert(0, REVIEW_SCRIPTS)
from paths import CONTEXT_REPO  # noqa: E402

RESULTS2 = os.path.join(CONTEXT_REPO, "results", "simulations", "replicates_4tp")
KINDS = ("shell1", "shell2", "grid", "fourier", "rho")
SORT = {
    "shell1": ["setting_id", "replicate", "model", "population"],
    "shell2": ["setting_id", "replicate", "model"],
    "grid": ["setting_id", "replicate", "grid_idx", "run_id"],
    "fourier": ["setting_id", "replicate", "j"],
    "rho": ["setting_id", "replicate", "grid_idx"],
}


def parse_args():
    p = argparse.ArgumentParser(description="(setting x replicate)-sharded sim_deconv runner")
    p.add_argument("--replicates", type=int, default=5)
    p.add_argument("--n-settings", type=int, default=9,
                   help="3 depths x 3 desync levels; verify with run_sim_deconv.py --list")
    p.add_argument("--setting-ids", default=None)
    p.add_argument("--replicate-ids", default=None)
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--stage", choices=["all", "fit", "estimate"], default="all",
                   help="forwarded to the driver; fit = save simulated data + fitted model to "
                        "--fits-dir (no CSVs), estimate = load them and run the estimators")
    p.add_argument("--fits-dir", default=None)
    p.add_argument("--out", default=os.path.join(RESULTS2, "sim_deconv_v2"),
                   help="output PREFIX (shards go to <prefix>_s*_r*_<kind>.csv)")
    return p.parse_known_args()


def main():
    args, passthrough = parse_args()
    prefix = os.path.abspath(args.out[:-4] if args.out.endswith(".csv") else args.out)
    shard_dir = os.path.join(os.path.dirname(prefix), "shards")
    os.makedirs(shard_dir, exist_ok=True)
    sids = ([int(x) for x in args.setting_ids.split(",")] if args.setting_ids
            else list(range(args.n_settings)))
    reps = ([int(x) for x in args.replicate_ids.split(",")] if args.replicate_ids
            else list(range(args.replicates)))

    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["MPLBACKEND"] = "Agg"

    jobs = []
    for sid in sids:
        for rep in reps:
            sp = os.path.join(shard_dir, f"{os.path.basename(prefix)}_s{sid}_r{rep}")
            jobs.append(dict(sid=sid, rep=rep, prefix=sp, log=sp + ".log", cmd=[
                sys.executable, DRIVER, "--setting-ids", str(sid), "--replicate-ids",
                str(rep), "--device", args.device, "--out", sp, *passthrough,
            ]))

    if args.stage != "all":
        passthrough += ["--stage", args.stage, "--fits-dir", os.path.abspath(args.fits_dir)]
        for j in jobs:
            j["cmd"] += ["--stage", args.stage, "--fits-dir", os.path.abspath(args.fits_dir)]

    def done(j):
        if args.stage == "fit":
            d = os.path.join(os.path.abspath(args.fits_dir), f"s{j['sid']}_r{j['rep']}")
            return all(os.path.exists(os.path.join(d, f)) for f in
                       ("adata.h5ad", "params.csv", "grid.csv", "meta.pkl"))
        return all(os.path.exists(f"{j['prefix']}_{k}.csv") for k in KINDS)

    jobs_all = list(jobs)
    if args.skip_existing:
        jobs = [j for j in jobs if not done(j)]
        print(f"[parallel] --skip-existing: {len(jobs_all) - len(jobs)} shard(s) reused")
    print(f"[parallel] {len(jobs)} shards, max_workers={args.max_workers}, "
          f"forwarded: {' '.join(passthrough) or '-'}")

    t0 = time.time()
    running, pending, failed = {}, list(jobs), []
    while pending or running:
        while pending and len(running) < args.max_workers:
            job = pending.pop(0)
            lf = open(job["log"], "w")
            proc = subprocess.Popen(job["cmd"], stdout=lf, stderr=subprocess.STDOUT, env=env)
            running[proc.pid] = (job, proc, lf, time.time())
            print(f"[parallel] launched s{job['sid']} r{job['rep']} (pid {proc.pid})",
                  flush=True)
        time.sleep(2.0)
        for pid, (job, proc, lf, tl) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            lf.close()
            del running[pid]
            if rc == 0 and done(job):
                n_done = len(jobs) - len(pending) - len(running) - len(failed)
                print(f"[parallel] s{job['sid']} r{job['rep']} DONE in {time.time() - tl:.0f}s "
                      f"({n_done}/{len(jobs)}, {time.time() - t0:.0f}s elapsed)", flush=True)
            else:
                failed.append(job)
                print(f"[parallel] s{job['sid']} r{job['rep']} FAILED rc={rc} -- {job['log']}",
                      flush=True)

    for k in (KINDS if args.stage != "fit" else ()):
        frames = [pd.read_csv(f"{j['prefix']}_{k}.csv", keep_default_na=False, na_values=[""])
                  for j in jobs_all
                  if j not in failed and os.path.exists(f"{j['prefix']}_{k}.csv")]
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        df = df.sort_values([c for c in SORT[k] if c in df.columns])
        df.to_csv(f"{prefix}_{k}.csv", index=False)
        print(f"[parallel] {k}: {len(df)} rows from {len(frames)} shards -> {prefix}_{k}.csv")
    print(f"[parallel] total {time.time() - t0:.0f}s")
    if failed:
        print(f"[parallel] WARNING: {len(failed)} failed: "
              f"{[(j['sid'], j['rep']) for j in failed]}")
        sys.exit(2)


if __name__ == "__main__":
    main()
