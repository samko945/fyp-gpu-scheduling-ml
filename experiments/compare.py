# python -m experiments.compare

# Compare: run every scheduler on the same jobs and cluster, then print a table.
# Also saves the results for the figures (docs/figures.md) in results/:
#   summary.csv: one row per scheduler, every printed metric
#   waits.csv: one row per measured (cohort) job per scheduler
# A scheduler = ordering (which waiting job starts next) + placement (which machine it goes on).
# Each comparison changes only one of the two:
#   ordering schedulers all use best fit; placement schedulers all use FCFS ordering.

from pathlib import Path

import pandas as pd

from model.baseline import median_estimates
from model.mlp import mlp_predict_one, train_mlp_with_history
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
    gpu_utilisation,
    jain_index,
    makespan,
    max_wait,
    mean_pass_completion,
    mean_turnaround,
    mean_wait,
    only_pass,
    p95_wait,
    p99_wait,
    throughput,
    to_seconds,
)
from sim.ordering import (
    fcfs_key,
    make_history_key,
    make_hybrid_e_key,
    make_hybrid_s_key,
    make_ml_key,
    sjf_oracle_key,
)
from sim.placement import BestFit, LeastLoaded, RoundRobin

CLUSTER_FRACTION = 0.5
RESULTS = Path("results")

jobs = load_jobs("data/jobs.parquet")
machines = shrink(load_machines("data/machines.parquet"), CLUSTER_FRACTION)

# Estimated duration for every job {job_id: seconds}, one dict per predictor, each learned from training rows only.
# Made once before the runs, so every scheduler sees the same numbers.
jobs_df = pd.read_parquet("data/jobs.parquet")
median = median_estimates(jobs_df, TRAIN_CUTOFF)
rf = rf_estimates(jobs_df, TRAIN_CUTOFF)
# RF with history: trained once here, but it estimates each job inside the run, from that run's history (make_history_key)
rf_hist, rf_vcs = train_rf_with_history(jobs_df, TRAIN_CUTOFF)
# Small neural network (MLP) on the same inputs, as a model-type comparison (settings chosen in analysis/model_comparison.py)
mlp, mlp_vcs = train_mlp_with_history(jobs_df, TRAIN_CUTOFF)

# name: (function that makes the ordering key for a run's recorder, function that makes a fresh placement object)
# Fresh every run, so nothing carries over: Round Robin's pointer, or the run's history.
SCHEDULERS = {
    # Ordering schedulers (placement: best fit)
    "FCFS + best fit": (lambda rec: fcfs_key, lambda: BestFit()),
    "SJF-oracle": (lambda rec: sjf_oracle_key, lambda: BestFit()),
    "ML-only (median)": (lambda rec: make_ml_key(median), lambda: BestFit()),
    "ML-only (RF)": (lambda rec: make_ml_key(rf), lambda: BestFit()),
    "ML-only (RF + history)": (
        lambda rec: make_history_key(rf_hist, rf_vcs, rec),
        lambda: BestFit(),
    ),
    # Hybrids: same RF + history model for confident jobs, different fallback (sim/ordering.py)
    "Hybrid-E (RF + history)": (
        lambda rec: make_hybrid_e_key(rf_hist, rf_vcs, rec),
        lambda: BestFit(),
    ),
    "Hybrid-S (RF + history)": (
        lambda rec: make_hybrid_s_key(rf_hist, rf_vcs, rec),
        lambda: BestFit(),
    ),
    # Same as two rows above, with the MLP instead of the RF: does the model type change the scheduling result?
    "ML-only (MLP + history)": (
        lambda rec: make_history_key(mlp, mlp_vcs, rec, predict=mlp_predict_one),
        lambda: BestFit(),
    ),
    "Hybrid-S (MLP + history)": (
        lambda rec: make_hybrid_s_key(mlp, mlp_vcs, rec, predict=mlp_predict_one),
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
print(f"Measured: jobs submitted {W_START} to {W_END} (test period only)")
print("All times in seconds\n")

# Table 1, per job: the cohort's waits and completion times. Printed as each run finishes.
# Table 2, cluster: the whole cluster over the window. Table 3: hybrid waits by branch.
# Tables 2 and 3 are collected and printed at the end.
print(
    f"{'Scheduler':<26}{'Mean wait':>11}{'p95':>8}{'p99':>8}{'Max':>9}"
    f"{'Turnaround':>12}{'Pass compl.':>13}{'Makespan':>10}"
)
cluster_lines = []
branch_lines = []
# Saved at the end: one dict per scheduler, and one dict per cohort job per scheduler
summary = []
job_waits = []

for name, (make_key, make_placement) in SCHEDULERS.items():
    # Fresh cluster, placement and recorder every run, so nothing carries over.
    recorder = Recorder()
    simulate(jobs, Cluster(machines), make_key(recorder), make_placement(), recorder)

    # Per-job metrics: only the jobs submitted in the window (the whole trace was simulated)
    rows = cohort(recorder.rows, start, end)
    # Cluster metrics: every job's run time inside the window, whenever it was submitted
    everything = recorder.rows
    passed = only_pass(everything)
    # Every metric once, in one dict: printed below and saved to summary.csv
    m = {
        "scheduler": name,
        "mean_wait": mean_wait(rows),
        "p95_wait": p95_wait(rows),
        "p99_wait": p99_wait(rows),
        "max_wait": max_wait(rows),
        "mean_turnaround": mean_turnaround(rows),
        "mean_pass_completion": mean_pass_completion(rows),
        "makespan": makespan(rows, start),
        "jobs_per_h": throughput(everything, start, end),
        "pass_jobs_per_h": throughput(passed, start, end),
        "gpu_util": gpu_utilisation(everything, machines, start, end),
        "pass_gpu_util": gpu_utilisation(passed, machines, start, end),
        "jain": jain_index(everything, machines, start, end),
    }
    summary.append(m)
    print(
        f"{name:<26}{m['mean_wait']:>11.0f}{m['p95_wait']:>8.0f}{m['p99_wait']:>8.0f}{m['max_wait']:>9.0f}"
        f"{m['mean_turnaround']:>12.0f}{m['mean_pass_completion']:>13.0f}{m['makespan']:>10.0f}",
        flush=True,
    )
    cluster_lines.append(
        f"{name:<26}{m['jobs_per_h']:>12.1f}{m['pass_jobs_per_h']:>12.1f}"
        f"{100 * m['gpu_util']:>10.1f}%"
        f"{100 * m['pass_gpu_util']:>10.1f}%"
        f"{m['jain']:>8.3f}"
    )

    # Each cohort job's wait, for the wait CDF and the hybrid branch figures.
    # branch: "ML" or "fallback" for the hybrids, empty for every other scheduler
    for job_id, row in rows.items():
        job_waits.append(
            {
                "scheduler": name,
                "job_id": job_id,
                "submit": row["submit"],
                "wait": row["start"] - row["submit"],
                "status": row["status"],
                "branch": recorder.branches.get(job_id, ""),
            }
        )

    # Hybrids only: how many jobs took each branch, and their waits
    if recorder.branches:
        for branch, group in sorted(by_branch(rows, recorder.branches).items()):
            share = 100 * len(group) / len(rows)
            branch_lines.append(
                f"{name:<26}{branch:>10}{len(group):>8}{share:>8.1f}%"
                f"{mean_wait(group):>11.0f}{p95_wait(group):>8.0f}{p99_wait(group):>8.0f}{max_wait(group):>9.0f}"
            )

print(
    f"\n{'Scheduler':<26}{'Jobs/h':>12}{'Pass jobs/h':>12}{'GPU util':>11}{'Pass util':>11}{'Jain':>8}"
)
print("\n".join(cluster_lines))

print(
    f"\n{'Hybrid':<26}{'Branch':>10}{'Jobs':>8}{'Share':>9}{'Mean wait':>11}{'p95':>8}{'p99':>8}{'Max':>9}"
)
print("\n".join(branch_lines))

# Save for the figures. Times in seconds since TRACE_START, like the recorder rows.
RESULTS.mkdir(exist_ok=True)
pd.DataFrame(summary).to_csv(RESULTS / "summary.csv", index=False)
pd.DataFrame(job_waits).to_csv(RESULTS / "waits.csv", index=False)
print(f"\nSaved {RESULTS / 'summary.csv'} and {RESULTS / 'waits.csv'}")
