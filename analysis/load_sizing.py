# python -m analysis.load_sizing

# Load sizing: How small should the cluster be so that jobs queue?
# On the full cluster no job ever waits, so every scheduler gives the same result. Try a few smaller clusters with FCFS and compare waits.


from sim.cluster import Cluster
from sim.engine import simulate
from sim.load import load_jobs, load_machines, shrink
from sim.metrics import mean_wait, p95_wait
from sim.ordering import fcfs_key
from sim.placement import BestFit
from sim.recorder import Recorder

jobs = load_jobs("data/jobs.parquet")
machines = load_machines("data/machines.parquet")

# Cluster sizes to try (fraction of machines kept)
# selected 50% = 1,248/2,490 GPUs: the first size with a clear queue using FCFS that is not extreme
SIZES = [0.4, 0.45, 0.5, 0.55, 0.6, 0.7]

for fraction in SIZES:
    smaller = shrink(machines, fraction)

    # Fresh cluster and recorder every run, so nothing carries over
    recorder = Recorder()
    simulate(jobs, Cluster(smaller), fcfs_key, BestFit(), recorder)

    percent = round(fraction * 100)
    gpus = sum(smaller.values())
    mean = round(mean_wait(recorder.rows))
    p95 = round(p95_wait(recorder.rows))
    print(f"{percent}%: {gpus} GPUs, mean wait {mean} s, p95 wait {p95} s")
