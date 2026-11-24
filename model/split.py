import pandas as pd

# Split by time, not at random, so the model never learns from the future.
# Train: submitted before the cut-off. Test: submitted at or after it.
TRAIN_CUTOFF = pd.Timestamp("2017-11-10 16:44:10")

# Validation block for tuning: the last 15% of training jobs by count.
# Tune by fitting at VAL_CUTOFF and scoring on [VAL_CUTOFF, TRAIN_CUTOFF). Never tune on test.
VAL_CUTOFF = pd.Timestamp("2017-10-31 23:15:53")


# TODO: walk-forward folds. Only one main cut-off is used for now.


# Rows the model may learn from, for a given cut-off.
def train_rows(df, cutoff):
    # Mask = one True/False per row. Comparing a column checks every row.
    submitted_before = df["submitted_time"] < cutoff

    # Must have finished by the cut-off: a job still running had no known duration yet (leakage). Real end time, as submit + duration misses queuing.
    finished_by = df["philly_last_end_time"] <= cutoff

    # & = True only where both are True. df[mask] keeps the True rows.
    return df[submitted_before & finished_by]


# Rows to score a model on: submitted in [start, end) and finished by end.
# Finished by end for the same reason as train_rows: a later duration wasn't known yet.
def val_rows(df, start, end):
    submitted_in = (df["submitted_time"] >= start) & (df["submitted_time"] < end)
    finished_by = df["philly_last_end_time"] <= end
    return df[submitted_in & finished_by]
