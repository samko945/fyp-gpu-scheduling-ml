# python -m experiments.compare

# Compare: run every scheduler on the same jobs and cluster, then print a table.
# A scheduler = ordering (which waiting job starts next) + placement (which machine it goes on).
# Each comparison changes only one of the two:
#   ordering schedulers all use best fit; placement schedulers all use FCFS ordering.

import pandas as pd

from model.baseline import median_estimates
from model.rf import rf_estimates, train_rf_with_history
from model.split import TRAIN_CUTOFF
from sim.cluster import Cluster
from sim.engine import simulate
from sim.load import load_jobs, load_machines, shrink
from sim.recorder import Recorder
from sim.metrics import (
    W_END,
    W_START,
    by_branch,
    cohort,
    makespan,
    mean_wait,
    p95_wait,
    to_seconds,
)
from sim.ordering import (
    fcfs_key,
    make_hybrid_e_key,
    make_hybrid_s_key,
    make_ml_key,
    make_rf_history_key,
    sjf_oracle_key,
)
from sim.placement import BestFit, LeastLoaded, RoundRobin

CLUSTER_FRACTION = 0.5

jobs = load_jobs("data/jobs.parquet")
machines = shrink(load_machines("data/machines.parquet"), CLUSTER_FRACTION)

# Estimated duration for every job {job_id: seconds}, one dict per predictor, each learned from training rows only.
# Made once before the runs, so every scheduler sees the same numbers.
jobs_df = pd.read_parquet("data/jobs.parquet")
median = median_estimates(jobs_df, TRAIN_CUTOFF)
rf = rf_estimates(jobs_df, TRAIN_CUTOFF)
# RF with history: trained once here, but it estimates each job inside the run, from that run's history (make_rf_history_key)
rf_hist, rf_vcs = train_rf_with_history(jobs_df, TRAIN_CUTOFF)

# name: (function that makes the ordering key for a run's recorder, function that makes a fresh placement object)
# Fresh every run, so nothing carries over: Round Robin's pointer, or the run's history.
SCHEDULERS = {
    # Ordering schedulers (placement: best fit)
    "FCFS + best fit": (lambda rec: fcfs_key, lambda: BestFit()),
    "SJF-oracle": (lambda rec: sjf_oracle_key, lambda: BestFit()),
    "ML-only (median)": (lambda rec: make_ml_key(median), lambda: BestFit()),
    "ML-only (RF)": (lambda rec: make_ml_key(rf), lambda: BestFit()),
    "ML-only (RF + history)": (
        lambda rec: make_rf_history_key(rf_hist, rf_vcs, rec),
        lambda: BestFit(),
    ),
    # Hybrids: same RF + history model for confident jobs, different fallback (sim/ordering.py)
    "Hybrid-E": (
        lambda rec: make_hybrid_e_key(rf_hist, rf_vcs, rec),
        lambda: BestFit(),
    ),
    "Hybrid-S": (
        lambda rec: make_hybrid_s_key(rf_hist, rf_vcs, rec),
        lambda: BestFit(),
    ),
    # Placement schedulers (ordering: FCFS)
    "FCFS + Round Robin": (lambda rec: fcfs_key, lambda: RoundRobin(machines)),
    "FCFS + Least Loaded": (lambda rec: fcfs_key, lambda: LeastLoaded(machines)),
}

# Measurement window in seconds, the same unit as the recorder rows
start, end = to_seconds(W_START), to_seconds(W_END)

print(
    f"{len(jobs)} jobs replayed, {sum(machines.values())} GPUs ({round(CLUSTER_FRACTION * 100)}% cluster)"
)
print(f"Measured: jobs submitted {W_START} to {W_END} (test period only)\n")
print(f"{'Scheduler':<26}{'Mean wait (s)':>15}{'p95 wait (s)':>15}{'Makespan (s)':>15}")

branch_lines = []  # hybrid waits split by branch, printed after the main table

for name, (make_key, make_placement) in SCHEDULERS.items():
    # Fresh cluster, placement and recorder every run, so nothing carries over.
    recorder = Recorder()
    simulate(jobs, Cluster(machines), make_key(recorder), make_placement(), recorder)

    # The whole trace was simulated; measure only the jobs submitted in the window
    rows = cohort(recorder.rows, start, end)

    mean = round(mean_wait(rows))
    p95 = round(p95_wait(rows))
    span = round(makespan(rows, start))
    print(f"{name:<26}{mean:>15}{p95:>15}{span:>15}", flush=True)

    # Hybrids only: how many jobs took each branch, and their mean wait
    if recorder.branches:
        for branch, group in sorted(by_branch(rows, recorder.branches).items()):
            share = 100 * len(group) / len(rows)
            branch_lines.append(
                f"{name:<26}{branch:>10}{len(group):>8}{share:>8.1f}%{round(mean_wait(group)):>15}{round(p95_wait(group)):>15}"
            )

print(
    f"\n{'Hybrid':<26}{'Branch':>10}{'Jobs':>8}{'Share':>9}{'Mean wait (s)':>15}{'p95 wait (s)':>15}"
)
print("\n".join(branch_lines))
