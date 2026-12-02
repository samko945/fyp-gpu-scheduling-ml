# python -m analysis.model_comparison

# Prediction accuracy of every predictor on the validation block, scored on the same jobs.
# Fit at VAL_CUTOFF, score on validation jobs (as analysis/rf_tuning.py). Only jobs submitted
# before TRAIN_CUTOFF are loaded, so test jobs can't influence anything here.
# The MLP's settings are picked here from a small grid fixed before running.

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model.baseline import median_estimates
from model.history import replay_features
from model.mlp import train_mlp_with_history
from model.rf import features, rf_estimates, train_rf_with_history
from model.split import TRAIN_CUTOFF, VAL_CUTOFF, val_rows

# The grid is fixed. Don't widen it after seeing the scores.
# Round 1 (4 settings: (32,) and (64, 32) x alpha 0.0001 and 0.01, learning rate 0.001) gave too small a search next to the RF's 30,
# so round 2 below was fixed BEFORE running it, to give the MLP a similar tuning effort. Round 1 is part of it.
# one layer of 32 or 64, or two layers (64 then 32)
HIDDEN_GRID = [(32,), (64,), (64, 32)]
ALPHA_GRID = [0.0001, 0.01, 1.0]  # weight penalty: small, medium, large
LEARNING_RATE_GRID = [0.001, 0.01]  # size of each weight update
# same rule as the RF tuning: within this of the best counts as a tie
TIE_TOLERANCE = 0.01

jobs = pd.read_parquet("data/jobs.parquet")
jobs = jobs[jobs["submitted_time"] < TRAIN_CUTOFF]  # drop the test period first
val_jobs = val_rows(jobs, VAL_CUTOFF, TRAIN_CUTOFF)
val_true_s = val_jobs["duration_s"].to_numpy()

# Validation jobs' history: only jobs that had finished by each job's submit (replay over real times)
val_history = replay_features(jobs).loc[val_jobs.index]


# log-MAE (primary, as in the RF tuning) and median absolute error in seconds
def score(val_est_s):
    log_mae = np.mean(np.abs(np.log(val_est_s) - np.log(val_true_s)))
    return log_mae, np.median(np.abs(val_est_s - val_true_s))


# Estimates in seconds for the validation jobs from a model trained with history features
def history_model_estimates(model, vcs):
    return np.exp(model.predict(features(val_jobs, vcs, val_history)))


# Run f and return (its result, seconds taken)
def timed(f, *args, **kwargs):
    t0 = time.perf_counter()
    result = f(*args, **kwargs)
    return result, time.perf_counter() - t0


# Cost of a model trained with history: training time, time to predict all validation jobs, size on disk.
# Training time includes replaying the history (the same for every model, timed separately below).
def report_cost(name, model_and_vcs, train_s):
    model, vcs = model_and_vcs
    X = features(val_jobs, vcs, val_history)
    _, predict_s = timed(model.predict, X)
    size_kb = len(pickle.dumps(model)) / 1024
    costs.append(
        f"{name:<40}{train_s:>10.1f}{1000 * predict_s:>14.0f}{size_kb:>12,.0f}"
    )


costs = []
results = []


def report(name, val_est_s):
    log_mae, median_ae = score(val_est_s)
    results.append({"predictor": name, "log_mae": log_mae, "median_ae_s": median_ae})
    print(
        f"{name:<40} log-MAE {log_mae:.3f}   median abs error {median_ae:>8,.0f} s",
        flush=True,
    )


print(f"Validation: {len(val_jobs)} jobs submitted {VAL_CUTOFF} to {TRAIN_CUTOFF}\n")
report(
    "Median baseline (per VC)",
    val_jobs["job_id"].map(median_estimates(jobs, VAL_CUTOFF)).to_numpy(),
)
report(
    "Base RF (no history)",
    val_jobs["job_id"].map(rf_estimates(jobs, VAL_CUTOFF)).to_numpy(),
)
# One CPU thread for everything, so the timings compare fairly (the RF already uses one core; numpy could use several for the MLP)
with threadpool_limits(limits=1):
    (rf, vcs), train_s = timed(train_rf_with_history, jobs, VAL_CUTOFF)
    report("RF + history", history_model_estimates(rf, vcs))
    report_cost("RF + history", (rf, vcs), train_s)

    for hidden in HIDDEN_GRID:
        for alpha in ALPHA_GRID:
            for lr in LEARNING_RATE_GRID:
                name = f"MLP {hidden}, alpha {alpha}, lr {lr}"
                (mlp, vcs), train_s = timed(
                    train_mlp_with_history,
                    jobs,
                    VAL_CUTOFF,
                    hidden=hidden,
                    alpha=alpha,
                    learning_rate=lr,
                )
                report(name, history_model_estimates(mlp, vcs))
                results[-1].update(hidden=hidden, alpha=alpha, lr=lr)
                report_cost(name, (mlp, vcs), train_s)

    # Replaying the training history, the shared part of every training time above
    _, replay_s = timed(replay_features, jobs[jobs["submitted_time"] < VAL_CUTOFF])

print(
    f"\nCost (one CPU thread). Training time includes ~{replay_s:.1f} s of history replay, shared by all"
)
print(f"{'Model':<40}{'Train (s)':>10}{'Predict (ms)':>14}{'Size (KB)':>12}")
print("\n".join(costs))

# Chosen MLP, the same rule as the RF tuning: everything within TIE_TOLERANCE of the best log-MAE is tied;
# among those, the simplest: fewest neurons, then the largest weight penalty, then the smaller learning rate
mlps = [r for r in results if "hidden" in r]
best_log_mae = min(r["log_mae"] for r in mlps)
tied = [r for r in mlps if r["log_mae"] <= best_log_mae + TIE_TOLERANCE]
chosen = min(tied, key=lambda r: (sum(r["hidden"]), -r["alpha"], r["lr"]))
print(
    f"\nMLP settings tried: {len(mlps)} (RF: 30). Tied with the best (within {TIE_TOLERANCE}): {len(tied)}"
)
print(
    f"Chosen MLP: {chosen['predictor']} (log-MAE {chosen['log_mae']:.3f}; best {best_log_mae:.3f})"
)

# Save for the figures (docs/figures.md): one row per predictor. The MLP rows also hold their hyperparameters
Path("results").mkdir(exist_ok=True)
pd.DataFrame(results).to_csv("results/model_accuracy.csv", index=False)
print("\nSaved results/model_accuracy.csv")
