"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_engine.py -v
"""

from sim.cluster import Cluster
from sim.engine import simulate
from sim.load import Job
from sim.ordering import fcfs_key, sjf_oracle_key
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
    jobs = [
        make_job(i, submit=i, duration_s=30, gpu_demand=1 + i % 4) for i in range(20)
    ]
    cluster = Cluster({"m1": 4, "m2": 4})
    rec = Recorder()
    simulate(jobs, cluster, fcfs_key, BestFit(), rec)
    assert len(rec.rows) == 20
    assert all(row["end"] is not None for row in rec.rows.values())
    assert cluster.free == {"m1": 4, "m2": 4}


def test_same_second_arrivals_are_all_seen_before_deciding():
    # Batching: handling
    # Three jobs arrive at the same second, each needs all 4 GPUs.
    # If the loop decided after each arrival, the longest (pushed first) would start alone and the shortest job would wait 10 h. Handling every arrival first lets SJF pick properly: shortest (5 min) next Y (1 h) -> longest (10 h)
    jobs = [
        make_job(1, submit=100, duration_s=36000, gpu_demand=4),
        make_job(2, submit=100, duration_s=3600, gpu_demand=4),
        make_job(3, submit=100, duration_s=300, gpu_demand=4),
    ]
    rows = run(jobs, {"m1": 4}, key=sjf_oracle_key)
    assert rows["application_1_3"]["start"] == 100  # shortest first
    assert rows["application_1_2"]["start"] == 400
    assert rows["application_1_1"]["start"] == 4000  # longest last


def test_job_arriving_as_gpus_free_starts_without_waiting():
    # Job 1 ends at 100, job 2 arrives at 100. The END is handled in the same batch, so the GPUs are free when the pass runs
    jobs = [
        make_job(1, submit=0, duration_s=100, gpu_demand=4),
        make_job(2, submit=100, duration_s=50, gpu_demand=4),
    ]
    rows = run(jobs, {"m1": 4})
    assert rows["application_1_2"]["start"] == 100


def test_small_job_waits_for_one_machine_instead_of_splitting():
    # Two 4-GPU machines. Jobs 1 and 2 (3 GPUs each) leave 1 GPU free on each machine.
    # Job 3 needs 2: there are 2 free in total, but on two machines, so it waits rather than splitting 1 + 1.
    # Job 4 needs 1, fits, and starts ahead of it (skip-ahead).
    # When job 1 ends at 100, m1 has room, so job 3 starts there, on one machine.
    jobs = [
        make_job(1, submit=0, duration_s=100, gpu_demand=3),
        make_job(2, submit=1, duration_s=1000, gpu_demand=3),
        make_job(3, submit=2, duration_s=50, gpu_demand=2),
        make_job(4, submit=3, duration_s=500, gpu_demand=1),
    ]
    rows = run(jobs, {"m1": 4, "m2": 4})
    assert rows["application_1_4"]["start"] == 3  # passed job 3
    assert rows["application_1_3"]["start"] == 100  # waited for a machine with room
    assert rows["application_1_3"]["placement"] == {"m1": 2}  # all on one machine


def test_skip_ahead_starts_smaller_job_behind_big_one():
    # Job 1 holds 2 of 4 GPUs. Job 2 (4 GPUs) is first in FCFS order but doesn't fit, so job 3 (2 GPUs) starts ahead of it. Otherwise 2 GPUs would sit idle while the big job waits
    jobs = [
        make_job(1, submit=0, duration_s=100, gpu_demand=2),
        make_job(2, submit=1, duration_s=50, gpu_demand=4),
        make_job(3, submit=2, duration_s=50, gpu_demand=2),
    ]
    rows = run(jobs, {"m1": 4})
    assert rows["application_1_3"]["start"] == 2  # skipped ahead
    assert rows["application_1_2"]["start"] == 100  # once both others end
