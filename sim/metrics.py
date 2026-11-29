# Metrics: computed afterwards from the recorder's raw rows
# rows = {job_id: {"submit", "start", "end", "status", "placement"}}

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
# numpy default percentile method (linear interpolation), the same for p99.
def p95_wait(rows):
    return float(np.percentile(waits(rows), 95))


# p99 and max: the very worst waits, which p95 can still hide (a few jobs waiting over a day)
def p99_wait(rows):
    return float(np.percentile(waits(rows), 99))


def max_wait(rows):
    return float(max(waits(rows)))


# Turnaround: submit to finish (wait + run time), every job whatever its status
def mean_turnaround(rows):
    return float(np.mean([row["end"] - row["submit"] for row in rows.values()]))


# "completion time": the turnaround of Pass jobs: (time per job submit to end)
def mean_pass_completion(rows):
    return mean_turnaround(only_pass(rows))


def only_pass(rows):
    return {job_id: row for job_id, row in rows.items() if row["status"] == "Pass"}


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


# Cluster metrics: what the whole cluster did during the window (18 Nov to 9 Dec).
# Unlike the per-job metrics above, they don't pick jobs by submit date (the cohort) every job running in the window counts, even one that started before 18 Nov or finishes after 9 Dec,
# but only its running time inside the window is counted (time_in_window cuts off the rest).
# e.g a job submitted 17 Nov, running until 19 Nov: only its 18-19 Nov counts here, and it's not in the cohort.
# Pass ALL recorder rows, not cohort(...). Same 3 weeks for every scheduler, so they compare fairly.


# Seconds of a job's run [row start, row end) that fall inside the window (0 if none)
def time_in_window(row, start, end):
    return max(0.0, min(row["end"], end) - max(row["start"], start))


# Throughput: jobs that finished inside the window, per hour.
# In this replay every scheduler finishes the same jobs eventually, so expect about the same value for all.
def throughput(rows, start, end):
    finished = sum(1 for row in rows.values() if start <= row["end"] < end)
    return finished / ((end - start) / 3600)


# GPU utilisation: share of all GPU time in the window that jobs actually used (0 to 1) machines = {machine: GPUs}, the (shrunk) cluster the run used
def gpu_utilisation(rows, machines, start, end):
    busy = sum(
        time_in_window(row, start, end) * sum(row["placement"].values())
        for row in rows.values()
    )
    return busy / (sum(machines.values()) * (end - start))


# Jain's fairness index for load balance across machines: 1 = every machine equally busy, 1/n = one machine does it all.
# x = each machine's busy fraction in the window (busy GPU-seconds / (its GPUs x window length)).
# A fraction, so 2-GPU and 8-GPU machines compare fairly. Unused machines count as 0, so imbalance isn't hidden.
def jain_index(rows, machines, start, end):
    busy = {machine: 0.0 for machine in machines}
    for row in rows.values():
        t = time_in_window(row, start, end)
        for machine, gpus in row["placement"].items():
            busy[machine] += t * gpus
    x = [busy[m] / (machines[m] * (end - start)) for m in machines]
    return sum(x) ** 2 / (len(x) * sum(v * v for v in x))
