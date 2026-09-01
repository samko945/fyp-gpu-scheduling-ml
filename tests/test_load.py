"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_load.py -v
"""

from sim.load import load_jobs, load_machines, parse_job_id

MACHINES = load_machines("data/machines.parquet")
JOBS = load_jobs("data/jobs.parquet")


def test_machines():
    assert len(MACHINES) == 552
    assert set(MACHINES.values()) == {2, 8}


def test_job_count():
    assert len(JOBS) == 111282


def test_jobs_sorted_by_submit():
    submits = [j.submit for j in JOBS]
    assert submits == sorted(submits)


def test_parse_job_id():
    assert parse_job_id("application_1504131676014_19342") == (1504131676014, 19342)


def test_9999_before_10000():
    # As text "10000" < "9999" ... as numbers 9999 comes first
    assert parse_job_id("application_1_9999") < parse_job_id("application_1_10000")
