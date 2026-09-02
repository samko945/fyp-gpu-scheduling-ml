"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_ordering.py -v
"""

from sim.load import Job
from sim.ordering import fcfs_key


# helper function for job testing
def make_job(job_id, submit):
    return Job(
        job_id=job_id,
        submit=submit,
        duration_s=100,
        gpu_demand=1,
        vc="vc",
        user="u",
        status="Pass",
    )


def test_fcfs_earliest_submit_first():
    # Later ID but earlier submit: submit wins
    early = make_job("application_1_2", submit=5)
    late = make_job("application_1_1", submit=10)
    assert sorted([late, early], key=fcfs_key) == [early, late]


def test_fcfs_same_submit_uses_counter():
    # Same second: lower counter arrived first
    a = make_job("application_1_10000", submit=0)
    b = make_job("application_1_9999", submit=0)
    assert sorted([a, b], key=fcfs_key) == [b, a]


def test_fcfs_same_submit_uses_rm_epoch_before_counter():
    # Earlier rm_epoch wins even with a bigger counter
    a = make_job("application_2_1", submit=0)
    b = make_job("application_1_500", submit=0)
    assert sorted([a, b], key=fcfs_key) == [b, a]
