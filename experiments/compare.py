# python -m experiments.compare

# Compare: run every scheduler on the same jobs and cluster, then print a table.
# Only the scheduler ordering key changes between runs, so differences come from the ordering.

import pandas as pd

from model.baseline import median_estimates
from model.rf import rf_estimates
from model.split import TRAIN_CUTOFF
from sim.cluster import Cluster
from sim.engine import simulate
from sim.load import load_jobs, load_machines, shrink
from sim.metrics import makespan, mean_wait, p95_wait
from sim.ordering import fcfs_key, make_ml_key, sjf_oracle_key
from sim.placement import BestFit
from sim.recorder import Recorder

CLUSTER_FRACTION = 0.5

jobs = load_jobs("data/jobs.parquet")
machines = shrink(load_machines("data/machines.parquet"), CLUSTER_FRACTION)

# Estimated duration for every job {job_id: seconds}, one dict per predictor, each learned from training rows only.
# Made once before the runs, so every scheduler sees the same numbers.
jobs_df = pd.read_parquet("data/jobs.parquet")
median = median_estimates(jobs_df, TRAIN_CUTOFF)
rf = rf_estimates(jobs_df, TRAIN_CUTOFF)

# name: ordering key
SCHEDULERS = {
    "FCFS": fcfs_key,
    "SJF-oracle": sjf_oracle_key,
    "ML-only (median)": make_ml_key(median),
    "ML-only (RF)": make_ml_key(rf),
}

print(
    f"{len(jobs)} jobs, {sum(machines.values())} GPUs ({round(CLUSTER_FRACTION * 100)}% cluster)\n"
)
print(f"{'Scheduler':<20}{'Mean wait (s)':>15}{'p95 wait (s)':>15}{'Makespan (s)':>15}")

for name, key in SCHEDULERS.items():
    # Fresh cluster, placement and recorder every run, so nothing carries over
    recorder = Recorder()
    simulate(jobs, Cluster(machines), key, BestFit(), recorder)

    mean = round(mean_wait(recorder.rows))
    p95 = round(p95_wait(recorder.rows))
    span = round(makespan(recorder.rows))
    print(f"{name:<20}{mean:>15}{p95:>15}{span:>15}")
