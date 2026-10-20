"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_baseline.py -v
"""

import pandas as pd

from model.baseline import median_estimates

CUTOFF = pd.Timestamp("2017-11-10 00:00")


# Make a table of jobs from (job_id, vc, duration, is_training) rows.
# Training jobs run on the day before the cut-off, test jobs the day after.
def make_jobs(rows):
    data = []
    for job_id, vc, duration, is_training in rows:
        day = "2017-11-09" if is_training else "2017-11-11"
        data.append(
            {
                "job_id": job_id,
                "vc": vc,
                "duration_s": duration,
                "submitted_time": pd.Timestamp(day + " 10:00"),
                "philly_last_end_time": pd.Timestamp(day + " 11:00"),
            }
        )
    return pd.DataFrame(data)


# VC A's training durations are 10 and 30, so its median is 20
def test_uses_vc_median():
    jobs = make_jobs(
        [
            ("a1", "A", 10, True),
            ("a2", "A", 30, True),
        ]
    )
    estimates = median_estimates(jobs, CUTOFF)
    assert estimates["a1"] == 20


# A test job's own duration (9999) must not change the estimate (no leakage)
def test_test_jobs_do_not_leak():
    jobs = make_jobs(
        [
            ("a1", "A", 10, True),
            ("a2", "A", 9999, False),
        ]
    )
    estimates = median_estimates(jobs, CUTOFF)
    assert estimates["a2"] == 10


# VC B has no training jobs, so it gets the median of all training jobs
def test_unknown_vc_uses_global_median():
    jobs = make_jobs(
        [
            ("a1", "A", 10, True),
            ("a2", "A", 30, True),
            ("b1", "B", 5, False),
        ]
    )
    estimates = median_estimates(jobs, CUTOFF)
    assert estimates["b1"] == 20
