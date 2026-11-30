"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_mlp.py -v
"""

import math

import numpy as np
import pandas as pd
import pytest

from model.history import replay_features
from model.mlp import mlp_predict_one, train_mlp_with_history
from model.rf import features, job_row
from sim.load import TRACE_START, Job

CUTOFF = pd.Timestamp("2017-10-10")


# 60 small fake jobs from 2 users: "fast" runs ~100 s, "slow" ~10,000 s.
def fake_jobs():
    rows = []
    for i in range(60):
        user = "fast" if i % 2 == 0 else "slow"
        duration = 100 if user == "fast" else 10_000
        submit = pd.Timestamp("2017-10-01") + pd.Timedelta(hours=3 * i)
        rows.append(
            {
                "job_id": f"application_1_{i}",
                "submitted_time": submit,
                "philly_last_end_time": submit + pd.Timedelta(seconds=duration),
                "duration_s": duration,
                "gpu_demand": 1,
                "vc": "A",
                "user": user,
            }
        )
    return pd.DataFrame(rows)


# The same data must give the same model, or results couldn't be reproduced (random_state=0).
def test_same_result_every_run():
    df = fake_jobs()
    a, vcs = train_mlp_with_history(df, CUTOFF)
    b, _ = train_mlp_with_history(df, CUTOFF)
    X = features(df, vcs, replay_features(df))
    assert np.array_equal(a.predict(X), b.predict(X))


# The first job has no history at all (NaN). The RF copes with NaN, a neural network can't,
# so the pipeline must fill it in and still give a normal number.
def test_handles_missing_history():
    df = fake_jobs()
    mlp, vcs = train_mlp_with_history(df, CUTOFF)
    history = replay_features(df)
    assert math.isnan(history.iloc[0]["hist_mean_log"])
    prediction = mlp.predict(features(df.iloc[[0]], vcs, history))[0]
    assert np.isfinite(prediction)


# It should learn from history: a "slow" user's job gets a longer estimate than a "fast" user's.
def test_learns_from_history():
    df = fake_jobs()
    mlp, vcs = train_mlp_with_history(df, CUTOFF)
    X = features(df, vcs, replay_features(df))
    estimates = mlp.predict(X)
    # users have history by now
    later = df.index[df["submitted_time"] >= pd.Timestamp("2017-10-04")]
    fast = estimates[[i for i in later if df.loc[i, "user"] == "fast"]].mean()
    slow = estimates[[i for i in later if df.loc[i, "user"] == "slow"]].mean()
    assert slow > fast


# mlp_predict_one (one job, used in the simulation) must give the same answer as predicting from the full feature table,
# including for a job with no history (NaN). This checks job_row puts the columns in the same order as features().
def test_predict_one_matches_predict():
    df = fake_jobs()
    mlp, vcs = train_mlp_with_history(df, CUTOFF)
    history = replay_features(df)
    # job 0 has no history, job 30 has plenty
    for i in [0, 30]:
        job = df.iloc[i]
        sim_job = Job(
            job_id=job["job_id"],
            submit=(job["submitted_time"] - TRACE_START).total_seconds(),
            duration_s=job["duration_s"],
            gpu_demand=job["gpu_demand"],
            vc=job["vc"],
            user=job["user"],
            status="Pass",
        )
        expected = np.exp(mlp.predict(features(df.iloc[[i]], vcs, history))[0])
        got = mlp_predict_one(mlp, job_row(sim_job, vcs, history.iloc[i]))
        assert got == pytest.approx(expected, rel=0.0001)
