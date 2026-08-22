from dataclasses import dataclass
import pandas as pd

# Trace start; submit times are seconds from here
TRACE_START = pd.Timestamp("2017-09-24 14:03:27")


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
