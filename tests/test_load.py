"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_load.py -v
"""

from sim.load import load_jobs, load_machines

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
