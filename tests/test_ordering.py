"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_ordering.py -v
"""

from sim.load import Job
from sim.ordering import fcfs_key, make_ml_key, sjf_oracle_key


# helper function for job testing
def make_job(job_id, submit, duration_s=100):
    return Job(
        job_id=job_id,
        submit=submit,
        duration_s=duration_s,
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


def test_sjf_shortest_first():
    # Shorter job wins even though it was submitted later
    long = make_job("application_1_1", submit=0, duration_s=500)
    short = make_job("application_1_2", submit=10, duration_s=50)
    assert sorted([long, short], key=sjf_oracle_key) == [short, long]


def test_sjf_same_duration_falls_back_to_tie_break():
    # Same duration: earlier submit wins, as in FCFS
    late = make_job("application_1_1", submit=10, duration_s=50)
    early = make_job("application_1_2", submit=5, duration_s=50)
    assert sorted([late, early], key=sjf_oracle_key) == [early, late]


def test_ml_key_shortest_estimate_first():
    # Orders by estimate, not true duration: a is really longer but estimated shorter
    a = make_job("application_1_1", submit=10, duration_s=500)
    b = make_job("application_1_2", submit=0, duration_s=50)
    key = make_ml_key({a.job_id: 5, b.job_id: 60})
    assert sorted([b, a], key=key) == [a, b]


def test_ml_key_same_estimate_uses_tie_break():
    # Equal estimates: earlier submit first
    a = make_job("application_1_1", submit=10)
    b = make_job("application_1_2", submit=0)
    key = make_ml_key({a.job_id: 5, b.job_id: 5})
    assert sorted([a, b], key=key) == [b, a]
