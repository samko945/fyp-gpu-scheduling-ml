# Metrics: computed afterwards from the recorder's raw rows
# rows = {job_id: {"submit", "start", "end", "placement"}}

import numpy as np
import pandas as pd

from sim.load import TRACE_START

# Define the measurement window and the rules

# The run replays the whole trace (training/validation/test)
# Jobs outside the window are simulated but not measured.
#   earlier jobs fill the cluster (warm up),
#   later jobs keep it busy while the cohort finishes (cool down).
# Dates: inside the test period, exactly 3 weeks. Starts at the first midnight after the cut-off
# when no jobs are waiting under any scheduler; ends before the trace winds down (evidence: analysis/measurement_window.ipynb).
W_START = pd.Timestamp("2017-11-18 00:00")
W_END = pd.Timestamp("2017-12-09 00:00")


# Recorder rows store times as seconds since TRACE_START, so convert a date the same way
def to_seconds(timestamp):
    return (timestamp - TRACE_START).total_seconds()


# Pick which jobs count to avoid
# Keep only the rows of jobs submitted in [start, end) (start included, end not), times in seconds.
# Filters jobs by SUBMIT time, which comes from the trace, so every scheduler is measured on the same jobs.
# A cohort job still counts if it finishes after end.
def cohort(rows, start, end):
    return {job_id: row for job_id, row in rows.items() if start <= row["submit"] < end}


# Waiting time per job: how long it sat in the queue before starting
def waits(rows):
    return [row["start"] - row["submit"] for row in rows.values()]


def mean_wait(rows):
    return float(np.mean(waits(rows)))


# 95th-percentile wait: shows the slow tail a mean hides (e.g SJF starving long jobs)
# numpy default percentile method (linear interpolation).
# TODO: add p99 and max wait, and state the percentile method
def p95_wait(rows):
    return float(np.percentile(waits(rows), 95))


# Time from start to the last job finishing.
# For the cohort, pass start = the window start (W_START in seconds).
# Default start: the first submit among the rows.
def makespan(rows, start=None):
    ends = [row["end"] for row in rows.values()]
    assert None not in ends, "makespan needs every job to have finished"
    if start is None:
        start = min(row["submit"] for row in rows.values())
    return max(ends) - start


# Split rows by the hybrid branch each job took (recorder.branches), so confident and fallback waits can be reported apart
def by_branch(rows, branches):
    groups = {}
    for job_id, row in rows.items():
        groups.setdefault(branches[job_id], {})[job_id] = row
    return groups
