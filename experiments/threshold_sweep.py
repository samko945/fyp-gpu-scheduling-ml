# python -m experiments.threshold_sweep

# Threshold sweep: how the hybrids change as the confidence threshold changes.
# A job takes the ML branch if its user has at least `threshold` finished jobs in its VC (sim/ordering.py).
#   low threshold: almost every job is confident, so the hybrid is close to ML-only (RF + history)
#   high threshold: more jobs fall back (Hybrid-S: oldest first, so closer to FCFS)
# Same jobs, cluster, window and model as experiments/compare.py; only the threshold changes.
# ML-only, FCFS and the oracle don't depend on the threshold: take them from results/summary.csv.
# Saves results/threshold_sweep.csv for the figure 5.7.

from pathlib import Path

import pandas as pd

from model.rf import train_rf_with_history
from model.split import TRAIN_CUTOFF
from sim.cluster import Cluster
from sim.engine import simulate
from sim.load import load_jobs, load_machines, shrink
from sim.metrics import (
    W_END,
    W_START,
    cohort,
    max_wait,
    mean_wait,
    p95_wait,
    p99_wait,
    to_seconds,
)
from sim.ordering import make_hybrid_e_key, make_hybrid_s_key
from sim.placement import BestFit
from sim.recorder import Recorder

# The values are fixed before running, so the sweep can't be tuned on the test results.
# Don't add values after seeing the results.
THRESHOLDS = [1, 3, 5, 10, 20]
# Same load as experiments/compare.py
CLUSTER_FRACTION = 0.5
RESULTS = Path("results")

HYBRIDS = {
    "Hybrid-E (RF + history)": make_hybrid_e_key,
    "Hybrid-S (RF + history)": make_hybrid_s_key,
}

jobs = load_jobs("data/jobs.parquet")
machines = shrink(load_machines("data/machines.parquet"), CLUSTER_FRACTION)
jobs_df = pd.read_parquet("data/jobs.parquet")
# The same RF + history model as compare.py, trained once
rf_hist, rf_vcs = train_rf_with_history(jobs_df, TRAIN_CUTOFF)
start, end = to_seconds(W_START), to_seconds(W_END)

print(
    f"{'Hybrid':<10}{'Threshold':>10}{'Fallback':>10}"
    f"{'Mean wait':>11}{'p95':>8}{'p99':>8}{'Max':>9}"
)
sweep = []
for threshold in THRESHOLDS:
    for name, make_key in HYBRIDS.items():
        # Fresh recorder and cluster every run, so nothing carries over
        recorder = Recorder()
        key = make_key(rf_hist, rf_vcs, recorder, threshold=threshold)
        simulate(jobs, Cluster(machines), key, BestFit(), recorder)

        rows = cohort(recorder.rows, start, end)
        # Share of measured jobs that took the fallback branch, reported at every threshold, so "hybrid close to ML-only" can be read as "few jobs fell back"
        n_fallback = sum(recorder.branches[j] == "fallback" for j in rows)
        m = {
            "hybrid": name,
            "threshold": threshold,
            "fallback_share": n_fallback / len(rows),
            "mean_wait": mean_wait(rows),
            "p95_wait": p95_wait(rows),
            "p99_wait": p99_wait(rows),
            "max_wait": max_wait(rows),
        }
        sweep.append(m)
        print(
            f"{name:<10}{threshold:>10}{100 * m['fallback_share']:>9.1f}%"
            f"{m['mean_wait']:>11.0f}{m['p95_wait']:>8.0f}{m['p99_wait']:>8.0f}{m['max_wait']:>9.0f}",
            flush=True,
        )

RESULTS.mkdir(exist_ok=True)
pd.DataFrame(sweep).to_csv(RESULTS / "threshold_sweep.csv", index=False)
print(f"\nSaved {RESULTS / 'threshold_sweep.csv'}")
