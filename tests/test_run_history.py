"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_run_history.py -v
"""

import numpy as np
import pandas as pd

from model.rf import features, job_row, predict_one, train_rf_with_history
from sim.cluster import Cluster
from sim.engine import simulate
from sim.recorder import Recorder
from sim.load import TRACE_START, Job
from sim.ordering import fcfs_key, make_rf_history_key
from sim.placement import BestFit


def make_job(counter, submit, duration_s, user="u", vc="A"):
    return Job(
        job_id=f"application_1_{counter}",
        submit=submit,
        duration_s=duration_s,
        gpu_demand=1,
        vc=vc,
        user=user,
        status="Pass",
    )


# Run FCFS with a Recorder on a 1-GPU cluster, so jobs queue behind each other.
# The key takes each job's snapshot when the engine first sorts it, exactly as the RF + history key does.
def run(jobs):
    recorder = Recorder()

    def key(job):
        recorder.snapshot(job)
        return fcfs_key(job)

    simulate(jobs, Cluster({"m1": 1}), key, BestFit(), recorder)
    return recorder


# The point of run history: a job only sees what finished IN THIS RUN.
# a runs 0-10. b waits for the GPU and runs 10-20. c is submitted at 15: a has finished, b is still running.
def test_only_jobs_finished_in_this_run_count():
    rec = run([make_job(1, 0, 10), make_job(2, 0, 10), make_job(3, 15, 10)])
    assert rec.snapshots["application_1_3"]["hist_n"] == 1
    assert rec.rows["application_1_3"]["start"] == 20  # c waited for b


# A job that finishes at the same moment another is submitted counts (end <= submit)
def test_same_time_finish_counts():
    rec = run([make_job(1, 0, 10), make_job(2, 10, 5)])
    assert rec.snapshots["application_1_2"]["hist_n"] == 1


# The snapshot is frozen at submit: jobs finishing later don't change it
def test_snapshot_is_frozen_at_submit():
    rec = run([make_job(1, 0, 10), make_job(2, 0, 10), make_job(3, 5, 10)])
    # c (submitted at 5) saw nothing; a and b finished later
    assert rec.snapshots["application_1_3"]["hist_n"] == 0


# A small trace for the RF tests: user "fast" ran 10 s jobs, user "slow" 10,000 s jobs, before the cut-off
CUTOFF = pd.Timestamp("2017-11-10 00:00")


def make_trace():
    rows = []
    for i in range(5):
        for user, duration in [("fast", 10), ("slow", 10000)]:
            submit = pd.Timestamp("2017-11-01 00:00") + pd.Timedelta(hours=i)
            rows.append(
                {
                    "job_id": f"application_1_{user}{i}",
                    "user": user,
                    "vc": "A",
                    "gpu_demand": 1,
                    "duration_s": duration,
                    "submitted_time": submit,
                    "philly_last_end_time": submit + pd.Timedelta(seconds=duration),
                }
            )
    return pd.DataFrame(rows)


# job_row must build the same columns, in the same order, as features() does for training
def test_job_row_matches_features():
    df = make_trace().iloc[:1]
    hist = {"hist_n": 3, "hist_mean_log": 2.5, "hist_last_log": 1.0}
    table = features(df, ["A", "B"], pd.DataFrame([hist], index=df.index))
    submit_s = (df["submitted_time"].iloc[0] - TRACE_START).total_seconds()
    job = Job("application_1_1", submit_s, 10, 1, "A", "fast", "Pass")
    assert np.array_equal(
        job_row(job, ["A", "B"], hist)[0], table.to_numpy(dtype=np.float32)[0]
    )


# predict_one gives the same answer as the forest's own predict
def test_predict_one_matches_predict():
    df = make_trace()
    rf, vcs = train_rf_with_history(df, CUTOFF, min_samples_leaf=1, max_depth=None)
    row = np.array([[1, 10, 2, 1, 3, 2.3, 2.3]], dtype=np.float32)
    table = pd.DataFrame(row, columns=rf.feature_names_in_)
    assert np.isclose(predict_one(rf, row), np.exp(rf.predict(table))[0])


# History reaches the model: during a run, a fast user's new job is estimated shorter than a slow user's
def test_history_reaches_the_estimate():
    rf, vcs = train_rf_with_history(
        make_trace(), CUTOFF, min_samples_leaf=1, max_depth=None
    )
    recorder = Recorder()
    recorder.history.add("fast", "A", 10)
    recorder.history.add("slow", "A", 10000)
    key = make_rf_history_key(rf, vcs, recorder)
    fast = key(make_job(1, 0, 100, user="fast"))[0]
    slow = key(make_job(2, 0, 100, user="slow"))[0]
    assert fast < slow
