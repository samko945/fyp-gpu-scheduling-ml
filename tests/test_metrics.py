"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_metrics.py -v
"""

import pytest

from sim.metrics import (
    W_END,
    W_START,
    by_branch,
    cohort,
    gpu_utilisation,
    jain_index,
    makespan,
    max_wait,
    mean_wait,
    p95_wait,
    p99_wait,
    throughput,
    time_in_window,
    to_seconds,
    waits,
)


# Builds one fake recorder row (same shape as sim/recorder.py), so tests don't need a simulation
def row(submit, start, end, status="Pass", placement=None):
    return {
        "submit": submit,
        "start": start,
        "end": end,
        "status": status,
        "placement": placement or {"m1": 1},
    }


# Three jobs with waits 0, 10, 20
ROWS = {
    "a": row(submit=0, start=0, end=50),
    "b": row(submit=5, start=15, end=40),
    "c": row(submit=10, start=30, end=100),
}


# Wait = start - submit (time spent in the queue). Mean, p95 and the branch split are all built on it, so if this is wrong, every wait result is wrong.
def test_wait_is_start_minus_submit():
    # a: 0-0, b: 15-5, c: 30-10
    assert waits(ROWS) == [0, 10, 20]


# Mean wait is the headline number in the results table, check it with an easy hand-worked case.
def test_mean_wait():
    # (0 + 10 + 20) / 3 = 10
    assert mean_wait(ROWS) == 10


# p95 = the wait that 95% of jobs beat; it shows the slow tail the mean hides.
# There are several ways to compute a percentile... this pins down which one numpy uses (linear interpolation), so the report can state it.
def test_p95_wait_sits_near_the_largest_wait():
    # linear interpolation: 95% of the way through [0, 10, 20] is 19
    assert p95_wait(ROWS) == pytest.approx(19)


# Makespan = time from the first submit to the last job finishing (how long the whole batch took).
def test_makespan_is_first_submit_to_last_end():
    # first submit is job a (0), last end is job c (100), so 100 - 0
    assert makespan(ROWS) == 100


# The cohort = the jobs we measure: those SUBMITTED in the window [start, end), start included, end not.
# Picking by submit time (from the trace) means every scheduler is measured on exactly the same jobs
def test_cohort_keeps_jobs_submitted_in_window():
    # submits: a 0, b 5, c 10. Window [5, 10) keeps only b
    assert list(cohort(ROWS, 5, 10)) == ["b"]


# A job submitted in the window still counts even if it finishes after the window ends.
# dropping late finishers would drop the long jobs, making waits look better than they are.
def test_cohort_keeps_job_that_finishes_late():
    # c is submitted at 10 and ends at 100, window [10, 20)
    assert list(cohort(ROWS, 10, 20)) == ["c"]


# Recorder rows use seconds since the trace start (2017-09-24 14:03:27), so the window dates must be converted the same way, or the wrong jobs would be measured.
def test_window_in_seconds():
    # Nov 18 00:00 is 54 days, 9 h 56 min 33 s after the trace start
    assert to_seconds(W_START) == 54 * 86400 + 9 * 3600 + 56 * 60 + 33
    # the window is exactly 3 weeks
    assert to_seconds(W_END) - to_seconds(W_START) == 21 * 86400


# Splits the hybrid jobs into confident (ML) and fallback, so their waits can be reported apart.
# without this, the cost to fallback jobs (mostly new users) would be hidden in the overall mean.
def test_by_branch_splits_rows():
    rows = {"a": {"submit": 0}, "b": {"submit": 1}, "c": {"submit": 2}}
    branches = {"a": "ML", "b": "fallback", "c": "ML"}
    groups = by_branch(rows, branches)
    assert set(groups["ML"]) == {"a", "c"}
    assert set(groups["fallback"]) == {"b"}


# p99 and max show the very worst waits, which p95 can hide (Hybrid-S's day-long waits for a few new users).
def test_p99_and_max_wait():
    # waits [0, 10, 20]: 99% of the way through is 19.8; the largest is 20
    assert p99_wait(ROWS) == pytest.approx(19.8)
    assert max_wait(ROWS) == 20


# Cluster metrics only count the part of a job that ran inside the window,
# so every scheduler is measured over exactly the same span of time.
def test_time_in_window_cuts_to_the_window():
    job = row(submit=0, start=10, end=50)
    assert time_in_window(job, 0, 100) == 40  # fully inside
    assert time_in_window(job, 30, 100) == 20  # started before the window: 30 to 50
    assert time_in_window(job, 60, 100) == 0  # finished before the window


# throughput counts jobs that FINISHED inside the window, per hour.
def test_throughput_per_hour():
    rows = {
        "a": row(submit=0, start=0, end=50),
        "b": row(submit=0, start=0, end=40),
        "c": row(submit=0, start=0, end=4000),  # finishes after the 1-hour window
    }
    assert throughput(rows, 0, 3600) == 2


# GPU utilisation = GPU time used / GPU time available. A job's GPU count matters, not just its length
def test_gpu_utilisation():
    # 2-GPU cluster, window 100 s = 200 GPU-seconds available.
    # One 1-GPU job running 0 to 50 uses 50 GPU-seconds -> 0.25
    rows = {"a": row(submit=0, start=0, end=50)}
    assert gpu_utilisation(rows, {"m1": 2}, 0, 100) == 0.25


# Jain's index: 1 when every machine is equally busy, lower when work piles onto some machines.
# idle machines must count (as 0), or an unbalanced cluster would look balanced
def test_jain_index_balanced_vs_one_idle():
    machines = {"m1": 1, "m2": 1}
    both = {
        "a": row(submit=0, start=0, end=100, placement={"m1": 1}),
        "b": row(submit=0, start=0, end=100, placement={"m2": 1}),
    }
    assert jain_index(both, machines, 0, 100) == 1
    # only m1 busy: x = [1, 0] -> 1^2 / (2 * 1) = 0.5
    one = {"a": row(submit=0, start=0, end=100, placement={"m1": 1})}
    assert jain_index(one, machines, 0, 100) == 0.5


# busy fraction, not raw GPU-seconds: a full 2-GPU machine and a full 8-GPU machine are equally busy
def test_jain_index_fair_across_machine_sizes():
    machines = {"small": 2, "big": 8}
    rows = {
        "a": row(submit=0, start=0, end=100, placement={"small": 2}),
        "b": row(submit=0, start=0, end=100, placement={"big": 8}),
    }
    assert jain_index(rows, machines, 0, 100) == 1
