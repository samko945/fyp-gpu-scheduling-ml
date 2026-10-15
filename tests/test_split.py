"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_split.py -v
"""

import pandas as pd

from model.split import TRAIN_CUTOFF, train_rows

CUTOFF = pd.Timestamp("2017-11-10 00:00")


# Make a table of jobs from (submit, end) pairs: one pair per row
def make_jobs(pairs):
    jobs = pd.DataFrame(pairs, columns=["submitted_time", "philly_last_end_time"])
    return jobs.apply(pd.to_datetime)  # text -> dates, so they compare with the cut-off


# Only a job submitted and finished before the cut-off is kept
def test_keeps_only_jobs_done_before_cutoff():
    jobs = make_jobs(
        [
            ("2017-11-09 10:00", "2017-11-09 12:00"),  # keep
            ("2017-11-09 10:00", "2017-11-10 12:00"),  # drop: still running at cut-off
            ("2017-11-10 10:00", "2017-11-10 12:00"),  # drop: submitted after cut-off
        ]
    )
    result = train_rows(jobs, CUTOFF)
    assert len(result) == 1
    assert result.index[0] == 0


# A job that ends exactly at the cut-off is kept
def test_job_ending_at_cutoff_is_kept():
    jobs = make_jobs([("2017-11-09 10:00", "2017-11-10 00:00")])
    assert len(train_rows(jobs, CUTOFF)) == 1


# On the real data: 77,892 jobs before the cut-off, minus 965 still running
def test_count_matches():
    jobs = pd.read_parquet("data/jobs.parquet")
    assert len(train_rows(jobs, TRAIN_CUTOFF)) == 77892 - 965
