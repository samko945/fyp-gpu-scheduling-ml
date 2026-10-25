from dataclasses import dataclass, field
import pandas as pd

# Trace start; submit times are seconds from here
TRACE_START = pd.Timestamp("2017-09-24 14:03:27")


# Split a job ID into two numbers, used to break ties between jobs
# submitted in the same second (lower number = arrived earlier)
# "application_1504131676014_19342" -> (1504131676014, 19342)
def parse_job_id(job_id):
    parts = job_id.split("_")
    # when the dataset's scheduler/resource-manager last restarted (jobs share it)
    rm_epoch = int(parts[1])
    # the job's number within that run, (counting up from the restart)
    counter = int(parts[2])
    return rm_epoch, counter


# One job in the simulation
@dataclass(frozen=True)
class Job:
    job_id: str
    submit: float
    duration_s: float
    gpu_demand: int
    vc: str
    user: str
    status: str
    # The two numbers inside the dataset's job_id (not new data about the job).
    # Filled automatically, not passed in (init=False). Only used to break ties
    rm_epoch: int = field(init=False)
    counter: int = field(init=False)

    # Runs right after a Job is created
    def __post_init__(self):
        rm_epoch, counter = parse_job_id(self.job_id)
        # Job is frozen, so self.rm_epoch = ... is blocked; this sets it once
        object.__setattr__(self, "rm_epoch", rm_epoch)
        object.__setattr__(self, "counter", counter)


# Load jobs from parquet, sorted by submit time
def load_jobs(path):
    df = pd.read_parquet(path)
    df["submit"] = (df["submitted_time"] - TRACE_START).dt.total_seconds()
    df = df.sort_values("submit", kind="stable")

    jobs = []
    for row in df.itertuples(index=False):
        jobs.append(
            Job(
                job_id=row.job_id,
                submit=row.submit,
                duration_s=row.duration_s,
                gpu_demand=int(row.gpu_demand),
                vc=row.vc,
                user=row.user,
                status=row.status,
            )
        )
    return jobs


# Load machines from parquet as {machine_id: n_gpus}
# Sorted by number (m2 before m10), so ties go to the lowest id
def load_machines(path):
    df = pd.read_parquet(path)

    # Collect (number, machine_id, n_gpus) for each machine, e.g. (10, "m10", 8)
    rows = []
    for row in df.itertuples(index=False):
        number = int(row.machine_id[1:])  # "m10" -> 10
        rows.append((number, row.machine_id, int(row.n_gpus)))

    # Sorting tuples compares the first item (the number) first
    rows.sort()

    machines = {}
    for number, machine_id, n_gpus in rows:
        machines[machine_id] = n_gpus
    return machines


# Shrink the cluster to a fraction of its machines, to create queueing.
# Keeps the same fraction of each machine size, so the 2-GPU / 8-GPU mix stays the same.
def shrink(machines, fraction):
    # Group machine IDs by GPU count: {2: [ids, ...], 8: [ids...]}
    by_size = {}
    for m, n_gpus in machines.items():
        if n_gpus not in by_size:
            by_size[n_gpus] = []
        by_size[n_gpus].append(m)

    # From each group, keep the first `keep` machines
    smaller = {}
    for n_gpus, ids in by_size.items():
        keep = round(len(ids) * fraction)
        for m in ids[:keep]:
            smaller[m] = n_gpus
    return smaller
