# python -m analysis.rf_tuning

# Tuning the RF: try a few settings and keep the best one.
# Train on jobs before VAL_CUTOFF, score on jobs from VAL_CUTOFF to TRAIN_CUTOFF.
# Test jobs (after TRAIN_CUTOFF) never get loaded here.

import numpy as np
import pandas as pd

from model.baseline import median_estimates
from model.rf import rf_estimates
from model.split import TRAIN_CUTOFF, VAL_CUTOFF, val_rows

# Values to try. I picked these before the first run and didn't change them after.
LEAF_GRID = [1, 5, 20, 50, 100, 200]  # values tried for min_samples_leaf
DEPTH_GRID = [None, 5, 10, 15, 20]  # values tried for max_depth
TIE_TOLERANCE = 0.01  # scores this close count as the same

jobs = pd.read_parquet("data/jobs.parquet")
# drop the test period before anything else
jobs = jobs[jobs["submitted_time"] < TRAIN_CUTOFF]

# Jobs to score on: submitted between the two cut-offs and already finished by TRAIN_CUTOFF
val_jobs = val_rows(jobs, VAL_CUTOFF, TRAIN_CUTOFF)
# real durations, same order as val_jobs
val_true_s = val_jobs["duration_s"].to_numpy()


# Compare {job_id: estimate in seconds} with the real durations of the validation jobs
def score_estimates(estimates):
    # same order as val_true_s
    val_est_s = val_jobs["job_id"].map(estimates).to_numpy()
    # log-MAE: average error on log-durations, this is what picks the setting
    log_mae = np.mean(np.abs(np.log(val_est_s) - np.log(val_true_s)))
    median_ae_s = np.median(
        np.abs(val_est_s - val_true_s)
    )  # just printed, not used to pick
    return log_mae, median_ae_s


print(
    f"Validation: {len(val_jobs)} jobs submitted {VAL_CUTOFF} to {TRAIN_CUTOFF}, finished by the cut-off"
)
baseline_log_mae, baseline_median_ae_s = score_estimates(
    median_estimates(jobs, VAL_CUTOFF)
)
print(
    f"Median baseline: log-MAE {baseline_log_mae:.3f}, median abs error {baseline_median_ae_s:,.0f} s\n"
)


# Train and score an RF for every pair: 6 x 5 = 30 runs
grid_results = []
for leaf in LEAF_GRID:
    for depth in DEPTH_GRID:
        log_mae, median_ae_s = score_estimates(
            rf_estimates(jobs, VAL_CUTOFF, min_samples_leaf=leaf, max_depth=depth)
        )
        grid_results.append(
            {
                "min_samples_leaf": leaf,
                "max_depth": depth,
                "log_mae": log_mae,
                "median_ae_s": median_ae_s,
            }
        )
        print(
            f"leaf {leaf:>3}, depth {str(depth):>4}: log-MAE {log_mae:.3f}, median abs error {median_ae_s:,.0f} s",
            flush=True,
        )

# Turn the 30 dicts into a table
grid_table = pd.DataFrame(grid_results)
grid_table["max_depth"] = grid_table["max_depth"].astype("Int64")  # <NA> = no limit

# Anything about as good as the best counts as a tie,
# then take the simplest one (biggest leaf, then shallowest depth)
best_log_mae = grid_table["log_mae"].min()
tied_settings = grid_table[grid_table["log_mae"] <= best_log_mae + TIE_TOLERANCE]
chosen_setting = tied_settings.sort_values(
    ["min_samples_leaf", "max_depth"],
    ascending=[False, True],  # largest leaf first, then shallowest depth
    na_position="last",  # no limit (<NA>) counts as deepest
).iloc[0]

print("\nAll settings, best first:")
print(grid_table.sort_values("log_mae").round(3).to_string(index=False))
print(f"\nTied with the best (within {TIE_TOLERANCE}): {len(tied_settings)} settings")
print(
    f"Chosen: min_samples_leaf={int(chosen_setting['min_samples_leaf'])}, max_depth={chosen_setting['max_depth']} "
    f"(log-MAE {chosen_setting['log_mae']:.3f}; median baseline {baseline_log_mae:.3f})"
)
if chosen_setting["log_mae"] >= baseline_log_mae:
    print(
        "No setting beats the median baseline on the validation jobs."
    )
