"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_load.py -v
"""

from sim.load import load_jobs, load_machines, parse_job_id, shrink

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


# Half of each size is kept: 2 of 4 small machines, 1 of 2 big ones
def test_shrink_keeps_mix():
    machines = {"m1": 2, "m2": 2, "m3": 2, "m4": 2, "m5": 8, "m6": 8}
    assert shrink(machines, 0.5) == {"m1": 2, "m2": 2, "m5": 8}


# Test shrink by 50% (2,490 GPUs gives 1,248 GPUs)
def test_shrink_real_cluster_to_half():
    assert sum(shrink(MACHINES, 0.5).values()) == 1248
