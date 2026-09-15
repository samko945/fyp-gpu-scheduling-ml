# Metrics: computed afterwards from the recorder's raw rows
# rows = {job_id: {"submit", "start", "end", "placement"}}

import numpy as np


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


# Time from the first job arriving to the last job finishing
# TODO: counts every job for now. Later, only count jobs submitted inside the measurement window, because the cluster is unusually quiet at the start and end of the trace, which makes every scheduler look better than it is
def makespan(rows):
    ends = [row["end"] for row in rows.values()]
    assert None not in ends, "makespan needs every job to have finished"
    first_submit = min(row["submit"] for row in rows.values())
    return max(ends) - first_submit
