import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from model.split import train_rows


# Features: All known at submit time, so none of them can leak the job's real duration.
def features(df, vcs):
    X = pd.DataFrame(index=df.index)
    #   gpu_demand, submit hour, day of week (0 = Monday), one 0/1 column per VC (one-hot)
    X["gpu_demand"] = df["gpu_demand"]
    X["hour"] = df["submitted_time"].dt.hour
    X["weekday"] = df["submitted_time"].dt.dayofweek
    # the VC columns to make. Always the training VCs, so a VC first seen after the cut-off just gets all zeros instead of a new column.
    for vc in vcs:
        X["vc_" + vc] = (df["vc"] == vc).astype(int)
    return X


# Random Forest regressor
# Predict each job's duration from its features.
#   - splits reduce variance (squared error)
#   - each leaf holds the average label of its training jobs,
#   - the forest averages the answers of the trees instead of a majority vote
# min_samples_leaf and max_depth are the two tuned settings. The defaults are the values chosen on the validation block (analysis/rf_tuning.py)
def rf_estimates(df, cutoff, min_samples_leaf=100, max_depth=5):
    train_df = train_rows(df, cutoff)
    vcs = sorted(train_df["vc"].unique())  # sorted, so column order never changes

    # Build the forest. Each setting has its own comment
    rf = RandomForestRegressor(
        n_estimators=100,  # 100 trees
        bootstrap=True,  # each tree learns from its own bootstrap sample of the data
        max_features=1.0,  # every split looks at ALL features
        max_depth=max_depth,  # how deep a tree may grow (None = no limit); shallower = less overfitting
        min_samples_leaf=min_samples_leaf,  # fewest jobs a leaf may hold; larger = smoother, less overfitting
        random_state=0,  # fixes the bootstrap randomness, so the same trees every run
        n_jobs=1,  # one CPU core: trees are averaged in the same order, so exactly the same result every run
    )
    # TODO: n_estimators and max_features are not tuned, only max_depth and min_samples_leaf

    # Train
    # Label = logarithmic duration, not seconds: durations run from 1s to days, and on raw seconds the few multi-day jobs would dominate the errors.
    rf.fit(features(train_df, vcs), np.log(train_df["duration_s"]))

    # Estimate: run every job down all trees, average their answers (log duration), then turn it back into seconds
    log_estimates = rf.predict(features(df, vcs))
    estimates = np.exp(log_estimates)

    # Returns {job_id: estimate in seconds}, the same shape as median_estimates.
    return dict(zip(df["job_id"], estimates))
