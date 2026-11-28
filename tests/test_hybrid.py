"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_hybrid.py -v
"""

import math

import numpy as np
import pytest

from sim.cluster import Cluster
from sim.engine import simulate
from sim.load import Job
from sim.ordering import MIN_HISTORY, make_hybrid_e_key, make_hybrid_s_key
from sim.placement import BestFit
from sim.recorder import Recorder

VCS = [
    "A"
]  # one VC, so the job row is: gpu, hour, weekday, VC A, hist_n, hist_mean_log, hist_last_log


# A fake RF so tests know the estimate in advance: it just returns the user's own average.
# predict_one (model/rf.py) reads rf.estimators_[i].tree_.predict(row), so the fake has the same shape.
class FakeTree:
    def predict(self, row):
        return np.array([[row[0, 5]]])  # column 5 = hist_mean_log


class FakeEstimator:
    tree_ = FakeTree()


class FakeRF:
    estimators_ = [FakeEstimator()]


FAKE_RF = FakeRF()


def make_job(counter, submit, user, duration_s=100, gpu_demand=1, vc="A"):
    return Job(
        job_id=f"application_1_{counter}",
        submit=submit,
        duration_s=duration_s,
        gpu_demand=gpu_demand,
        vc=vc,
        user=user,
        status="Pass",
    )


# Fake a run where some jobs have already finished, so tests can skip the simulation.
# history = {user: [duration of each finished job]}, all in VC "A"
def recorder_with(history):
    recorder = Recorder()
    for user, durations in history.items():
        for d in durations:
            recorder.history.add(user, "A", d)
    return recorder


# The estimate a key gives a job (first item of its sort tuple)
def estimate(key, job):
    return key(job)[0]


# "old" has 5 finished jobs: enough, so the hybrid trusts the RF (ML branch)
# "new" has only 1: too few, so it takes the fallback branch
HISTORY = {"old": [1000] * MIN_HISTORY, "new": [10]}


# The 5-job check picks each job's branch, so everything else depends on it.
# The branch is also stored in the recorder, so compare.py can report confident and fallback waits separately.
def test_branch_uses_threshold_and_is_recorded():
    rec = recorder_with(HISTORY)
    key = make_hybrid_e_key(FAKE_RF, VCS, rec)
    key(make_job(1, 0, "old"))
    key(make_job(2, 0, "new"))
    assert rec.branches == {"application_1_1": "ML", "application_1_2": "fallback"}


# Each branch gets the right estimate. A fallback user has too few jobs to trust their own average, so they get the VC's average instead (all users' finished jobs in that VC).
def test_hybrid_e_estimates():
    rec = recorder_with(HISTORY)
    key = make_hybrid_e_key(FAKE_RF, VCS, rec)
    # confident: RF estimate (the fake returns the user's own average, 1000 s)
    assert estimate(key, make_job(1, 0, "old")) == pytest.approx(1000)
    # fallback: VC average over ALL its finished jobs (5 x 1000 s and 1 x 10 s), averaged in log
    vc_mean = math.exp((5 * math.log(1000) + math.log(10)) / 6)
    assert estimate(key, make_job(2, 0, "new")) == pytest.approx(vc_mean)


# Hybrid-E puts every job in one shortest-first line, so a fallback job with a short estimate can jump ahead of a confident one. This is the main difference from Hybrid-S.
def test_hybrid_e_fallback_can_go_first():
    rec = recorder_with({"old": [100_000] * MIN_HISTORY, "new": [10]})
    key = make_hybrid_e_key(FAKE_RF, VCS, rec)
    confident = make_job(1, 0, "old")  # estimate 100,000 s
    fallback = make_job(2, 5, "new")  # VC average, much shorter
    assert sorted([confident, fallback], key=key) == [fallback, confident]


# At the very start of a run no job has finished, so there is no average to use (NaN = "not a number").
# NaN can't be compared, so sorting would go wrong. Instead the job gets inf (infinity) and simply goes last.
def test_hybrid_e_no_history_at_all_waits_behind():
    key = make_hybrid_e_key(FAKE_RF, VCS, Recorder())
    assert estimate(key, make_job(1, 0, "new")) == math.inf


# The main Hybrid-S rule: every confident job comes before every fallback job, even an older one.
# Confident jobs are shortest first; fallback jobs are oldest first (FCFS).
def test_hybrid_s_confident_first_then_fcfs():
    rec = recorder_with(
        {"old": [1000] * MIN_HISTORY, "old2": [10] * MIN_HISTORY, "new": [10]}
    )
    key = make_hybrid_s_key(FAKE_RF, VCS, rec)
    long_conf = make_job(1, 50, "old")  # estimate 1000 s
    short_conf = make_job(2, 60, "old2")  # estimate 10 s
    early_fb = make_job(3, 0, "new")
    late_fb = make_job(4, 10, "new2")  # no history at all: also fallback
    order = sorted([late_fb, long_conf, early_fb, short_conf], key=key)
    assert order == [short_conf, long_conf, early_fb, late_fb]


# Being at the back doesn't mean never starting: if the confident job in front doesn't fit, the engine skips it and starts the fallback job instead (skip-ahead), so free GPUs aren't wasted.
def test_hybrid_s_fallback_starts_by_skip_ahead():
    # 2-GPU machine, one GPU busy until t=500. At t=10 the confident 2-GPU job can't fit, so the fallback 1-GPU job behind it starts straight away.
    rec = recorder_with(HISTORY)
    blocker = make_job(1, 0, "other", duration_s=500)
    big = make_job(2, 10, "old", gpu_demand=2)
    small = make_job(3, 10, "new")
    key = make_hybrid_s_key(FAKE_RF, VCS, rec)
    simulate([blocker, big, small], Cluster({"m1": 2}), key, BestFit(), rec)
    assert rec.rows[small.job_id]["start"] == 10
    assert rec.rows[big.job_id]["start"] == 500
