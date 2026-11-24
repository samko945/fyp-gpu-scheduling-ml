"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_rf.py -v
"""

import pandas as pd

from model.rf import rf_estimates

CUTOFF = pd.Timestamp("2017-11-10 00:00")


# Make a table of jobs from (job_id, vc, gpus, duration, is_training) rows.
# Training jobs run on the day before the cut-off, test jobs the day after.
def make_jobs(rows):
    data = []
    for job_id, vc, gpus, duration, is_training in rows:
        day = "2017-11-09" if is_training else "2017-11-11"
        data.append(
            {
                "job_id": job_id,
                "vc": vc,
                "gpu_demand": gpus,
                "duration_s": duration,
                "submitted_time": pd.Timestamp(day + " 10:00"),
                "philly_last_end_time": pd.Timestamp(day + " 11:00"),
            }
        )
    return pd.DataFrame(data)


# Changing a test job's real duration must not change any prediction (no leakage)
def test_test_jobs_do_not_leak():
    rows = [
        ("a1", "A", 1, 10, True),
        ("a2", "A", 8, 1000, True),
        ("a3", "A", 1, 50, False),
    ]
    before = rf_estimates(make_jobs(rows), CUTOFF)

    rows[2] = ("a3", "A", 1, 999999, False)
    after = rf_estimates(make_jobs(rows), CUTOFF)

    assert before == after


# Same input, same output: the fixed seed makes runs repeatable
def test_same_result_every_run():
    jobs = make_jobs(
        [
            ("a1", "A", 1, 10, True),
            ("a2", "A", 8, 1000, True),
            ("a3", "A", 2, 300, True),
        ]
    )
    assert rf_estimates(jobs, CUTOFF) == rf_estimates(jobs, CUTOFF)


# The tuned settings must actually change the model: with min_samples_leaf as big as the training set, every tree is one leaf, so every job gets the same estimate
def test_min_samples_leaf_reaches_the_model():
    jobs = make_jobs(
        [
            ("a1", "A", 1, 10, True),
            ("a2", "A", 8, 1000, True),
            ("a3", "A", 2, 300, True),
        ]
    )
    estimates = rf_estimates(jobs, CUTOFF, min_samples_leaf=3)
    assert len(set(estimates.values())) == 1
    assert len(set(rf_estimates(jobs, CUTOFF, min_samples_leaf=1).values())) > 1
