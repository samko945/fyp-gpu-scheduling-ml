"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_engine.py -v
"""

from sim.cluster import Cluster
from sim.engine import simulate
from sim.load import Job
from sim.ordering import fcfs_key
from sim.placement import BestFit
from sim.recorder import Recorder


# helper function for job testing
def make_job(counter, submit, duration_s, gpu_demand):
    return Job(
        job_id=f"application_1_{counter}",
        submit=submit,
        duration_s=duration_s,
        gpu_demand=gpu_demand,
        vc="vc",
        user="u",
        status="Pass",
    )


# Run one simulation on a cluster, return the recorder's rows
def run(jobs, capacity, key=fcfs_key):
    rec = Recorder()
    simulate(jobs, Cluster(capacity), key, BestFit(), rec)
    return rec.rows


def test_single_job_starts_on_arrival():
    rows = run([make_job(1, submit=10, duration_s=100, gpu_demand=2)], {"m1": 4})
    row = rows["application_1_1"]
    assert (row["start"], row["end"]) == (10, 110)
    assert row["placement"] == {"m1": 2}


def test_second_job_waits_for_gpus():
    # Each needs all 4 GPUs, so job 2 can only start when job 1 ends
    jobs = [
        make_job(1, submit=0, duration_s=100, gpu_demand=4),
        make_job(2, submit=5, duration_s=50, gpu_demand=4),
    ]
    rows = run(jobs, {"m1": 4})
    assert rows["application_1_2"]["start"] == 100
    assert rows["application_1_2"]["end"] == 150


def test_jobs_that_fit_together_run_together():
    # 2 + 2 GPUs fit on a 4-GPU machine, so neither waits
    jobs = [
        make_job(1, submit=0, duration_s=100, gpu_demand=2),
        make_job(2, submit=0, duration_s=100, gpu_demand=2),
    ]
    rows = run(jobs, {"m1": 4})
    assert rows["application_1_1"]["start"] == 0
    assert rows["application_1_2"]["start"] == 0


def test_every_job_finishes_and_gpus_are_returned():
    jobs = [make_job(i, submit=i, duration_s=30, gpu_demand=1 + i % 4) for i in range(20)]
    cluster = Cluster({"m1": 4, "m2": 4})
    rec = Recorder()
    simulate(jobs, cluster, fcfs_key, BestFit(), rec)
    assert len(rec.rows) == 20
    assert all(row["end"] is not None for row in rec.rows.values())
    assert cluster.free == {"m1": 4, "m2": 4}
