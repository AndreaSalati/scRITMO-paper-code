"""
Parallel runner for run_sim_ramp_fish.py (the SABER-FISH ramp digital twin).

One shard = one (scenario, replicate) pair = ONE refit + both sigma=0 grid variants + every
estimator (twin / deconv_vector_pooled / deconv_vector_pertp x use_circular_mean True/False)
+ the two oracles -- the smallest atom, because all estimators must see the same fit.

Every shard writes <prefix>_s<sid>_r<rep>_{shell1,shell2,trend,frame,grid}.csv + a .log into
results/sigma_bio_ramp/shards/; at the end they are concatenated to <prefix>_<kind>.csv.

Usage:
  conda run -n torch python run_sim_ramp_fish_parallel.py --replicates 10 --max-workers 3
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
DRIVER = os.path.join(HERE, "run_sim_ramp_fish.py")
CONTEXT_REPO = os.path.dirname(os.path.dirname(HERE))  # repo root

RESULTS2 = os.path.join(CONTEXT_REPO, "results", "sigma_bio_ramp")
KINDS = ("shell1", "shell2", "trend", "frame", "grid")
SORT = {
    "shell1": ["scenario_id", "replicate", "model", "circ", "t"],
    "shell2": ["scenario_id", "replicate", "model", "circ", "scope"],
    "trend": ["scenario_id", "replicate", "model", "circ", "scope", "fit"],
    "frame": ["scenario_id", "replicate"],
    "grid": ["scenario_id", "replicate", "grid_idx"],
}


def parse_args():
    p = argparse.ArgumentParser(description="(scenario x replicate)-sharded ramp-FISH runner")
    p.add_argument("--replicates", type=int, default=10)
    p.add_argument("--n-settings", type=int, default=2, help="0 = ramp, 1 = null")
    p.add_argument("--setting-ids", default=None)
    p.add_argument("--replicate-ids", default=None)
    p.add_argument("--max-workers", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--out", default=os.path.join(RESULTS2, "sim_ramp_fish"),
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
                sys.executable, DRIVER, "--scenario-ids", str(sid), "--replicate-ids",
                str(rep), "--device", args.device, "--out", sp, *passthrough,
            ]))

    def done(j):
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

    for k in KINDS:
        frames = []
        for j in jobs_all:
            fp = f"{j['prefix']}_{k}.csv"
            if j in failed or not os.path.exists(fp):
                continue
            try:
                frames.append(pd.read_csv(fp, keep_default_na=False, na_values=[""]))
            except pd.errors.EmptyDataError:  # e.g. the grid of a --hier-only run
                pass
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
