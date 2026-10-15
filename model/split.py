import pandas as pd

# Split by time, not at random, so the model never learns from the future.
# Train: submitted before the cut-off. Test: submitted at or after it.
TRAIN_CUTOFF = pd.Timestamp("2017-11-10 16:44:10")


# TODO: walk-forward folds. Only one main cut-off is used for now.


# Rows the model may learn from, for a given cut-off.
def train_rows(df, cutoff):
    # Mask = one True/False per row. Comparing a column checks every row.
    submitted_before = df["submitted_time"] < cutoff

    # Must have finished by the cut-off: a job still running had no known duration yet (leakage). Real end time, as submit + duration misses queuing.
    finished_by = df["philly_last_end_time"] <= cutoff

    # & = True only where both are True. df[mask] keeps the True rows.
    return df[submitted_before & finished_by]
