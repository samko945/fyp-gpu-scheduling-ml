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
    makespan,
    mean_wait,
    p95_wait,
    to_seconds,
    waits,
)


# Builds one fake recorder row (same shape as sim/recorder.py), so tests don't need a simulation
def row(submit, start, end):
    return {"submit": submit, "start": start, "end": end, "placement": {"m1": 1}}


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
# Picking by submit time (from the trace) means every scheduler is measured on exactly the same jobs.
def test_cohort_keeps_jobs_submitted_in_window():
    # submits: a 0, b 5, c 10. Window [5, 10) keeps only b
    assert list(cohort(ROWS, 5, 10)) == ["b"]


# A job submitted in the window still counts even if it finishes after the window ends.
# Dropping late finishers would drop the long jobs, making waits look better than they are.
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
# Without this, the cost to fallback jobs (mostly new users) would be hidden in the overall mean.
def test_by_branch_splits_rows():
    rows = {"a": {"submit": 0}, "b": {"submit": 1}, "c": {"submit": 2}}
    branches = {"a": "ML", "b": "fallback", "c": "ML"}
    groups = by_branch(rows, branches)
    assert set(groups["ML"]) == {"a", "c"}
    assert set(groups["fallback"]) == {"b"}
