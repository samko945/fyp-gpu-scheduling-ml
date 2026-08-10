import pandas as pd

# Train: submitted_time < TRAIN_CUTOFF
# Test: submitted_time >= TRAIN_CUTOFF
TRAIN_CUTOFF = pd.Timestamp("2017-11-10 16:44:10")
