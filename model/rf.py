import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from model.history import replay_features
from model.split import train_rows
from sim.load import TRACE_START

# History columns the RF learns from (model/history.py). hist_n tells the forest how much to trust the other two.
HISTORY_COLUMNS = ["hist_n", "hist_mean_log", "hist_last_log"]


# Features: All known at submit time, so none of them can leak the job's real duration.
# history: history features for these rows (from replay_features), or None for submit-time features only.
def features(df, vcs, history=None):
    X = pd.DataFrame(index=df.index)
    #   gpu_demand, submit hour, day of week (0 = Monday), one 0/1 column per VC (one-hot)
    X["gpu_demand"] = df["gpu_demand"]
    X["hour"] = df["submitted_time"].dt.hour
    X["weekday"] = df["submitted_time"].dt.dayofweek
    # the VC columns to make. Always the training VCs, so a VC first seen after the cut-off just gets all zeros instead of a new column.
    for vc in vcs:
        X["vc_" + vc] = (df["vc"] == vc).astype(int)
    if history is not None:
        for col in HISTORY_COLUMNS:
            X[col] = history.loc[df.index, col]
    return X


# Random Forest regressor
# Predict each job's duration from its features.
#   - each split is chosen to reduce impurity (for regression: squared error)
#   - each leaf node holds the average target of its training jobs,
#   - the forest averages the answers of the trees instead of a majority vote
# min_samples_leaf and max_depth are the two tuned hyperparameters. The defaults are the values chosen on the validation block (analysis/rf_tuning.py)
def make_forest(min_samples_leaf, max_depth):
    # Build the forest. Each hyperparameter has its own comment
    return RandomForestRegressor(
        n_estimators=100,  # 100 trees
        bootstrap=True,  # each tree is built from its own bootstrapped dataset (sampled with replacement)
        max_features=1.0,  # random subset of features at each split: here all of them, so only bootstrap sampling makes the trees differ
        max_depth=max_depth,  # maximum depth (None = no limit); shallower = less overfitting
        min_samples_leaf=min_samples_leaf,  # minimum samples in each leaf; larger = smoother, less overfitting
        random_state=0,  # fixes the bootstrap randomness, so the same trees every run
        n_jobs=1,  # one CPU core: trees are averaged in the same order, so exactly the same result every run
    )
    # TODO: n_estimators and max_features are not tuned, only max_depth and min_samples_leaf


# Base features only (no history), estimates for every job at once. Used by ML-only (RF) and the tuning script.
def rf_estimates(df, cutoff, min_samples_leaf=100, max_depth=5):
    train_df = train_rows(df, cutoff)
    vcs = sorted(train_df["vc"].unique())  # sorted, so column order never changes
    rf = make_forest(min_samples_leaf, max_depth)

    # Train
    # Target = logarithmic duration, not seconds: durations run from 1s to days, and on raw seconds the few multi-day jobs would dominate the errors.
    rf.fit(features(train_df, vcs), np.log(train_df["duration_s"]))

    # Estimate: run every job down all trees, average their answers (log duration), then turn it back into seconds
    log_estimates = rf.predict(features(df, vcs))
    estimates = np.exp(log_estimates)

    # Returns {job_id: estimate in seconds}, the same shape as median_estimates.
    return dict(zip(df["job_id"], estimates))


# With history: train once on the training rows, then predict one job at a time inside the simulation (sim/ordering.py, make_rf_history_key).
# Training history comes from the real trace; training rows only, so no test-period job is ever seen.
# Returns (forest, vcs). Uses the hyperparameters (leaf/depth) chosen for the base RF on the validation block; not re-tuned for the new features.
# TODO: hyperparameters reused, not re-tuned for the history features
def train_rf_with_history(df, cutoff, min_samples_leaf=100, max_depth=5):
    train_df = train_rows(df, cutoff)
    vcs = sorted(train_df["vc"].unique())
    rf = make_forest(min_samples_leaf, max_depth)
    rf.fit(
        features(train_df, vcs, replay_features(train_df)),
        np.log(train_df["duration_s"]),
    )
    return rf, vcs


# One job's feature row, in the same column order as features(). job: a sim Job. hist: History.features() output
def job_row(job, vcs, hist):
    submitted = TRACE_START + pd.Timedelta(seconds=job.submit)
    row = [job.gpu_demand, submitted.hour, submitted.dayofweek]
    row += [int(job.vc == vc) for vc in vcs]
    row += [hist[col] for col in HISTORY_COLUMNS]
    return np.array([row], dtype=np.float32)


# Estimate in seconds for one job: the average of all the trees' guesses.
# Same answer as rf.predict, but rf.predict is slow for one row at a time (15 ms vs 0.7 ms per job, x 111k jobs).
def predict_one(rf, row):
    guesses = [tree.tree_.predict(row)[0, 0] for tree in rf.estimators_]  # one log-duration guess per tree
    return float(np.exp(sum(guesses) / len(guesses)))  # average them, then turn log-duration back into seconds
