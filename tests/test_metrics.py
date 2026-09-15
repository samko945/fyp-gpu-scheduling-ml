"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_metrics.py -v
"""

import pytest

from sim.metrics import makespan, mean_wait, p95_wait, waits


# helper function for recorder rows
def row(submit, start, end):
    return {"submit": submit, "start": start, "end": end, "placement": {"m1": 1}}


# Three jobs with waits 0, 10, 20
ROWS = {
    "a": row(submit=0, start=0, end=50),
    "b": row(submit=5, start=15, end=40),
    "c": row(submit=10, start=30, end=100),
}


# wait is the base for every wait metric, so if it's wrong, they all are
def test_wait_is_start_minus_submit():
    # a: 0-0, b: 15-5, c: 30-10
    assert waits(ROWS) == [0, 10, 20]


# checks the average
def test_mean_wait():
    # (0 + 10 + 20) / 3 = 10
    assert mean_wait(ROWS) == 10


# confirm which percentile method numpy uses
def test_p95_wait_sits_near_the_largest_wait():
    # linear interpolation: 95% of the way through [0, 10, 20] is 19
    assert p95_wait(ROWS) == pytest.approx(19)


# makespan must start at the first submit and stop at the last finish
def test_makespan_is_first_submit_to_last_end():
    # first submit is job a (0), last end is job c (100), so 100 - 0
    assert makespan(ROWS) == 100
