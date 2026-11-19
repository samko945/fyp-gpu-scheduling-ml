# Engine: the one loop every scheduler runs through.
# Discrete-event simulation: the clock jumps from event to event, nothing happens in between, so no time is spent "running" jobs.

# Only `key` and `placement` differ between schedulers. Every shared rule (batching, skip-ahead) lives here, so the comparison is fair.

import heapq
import itertools

# Event `kind`: fixed label for what an event is
# "END" < "SUBMIT" alphabetically, so ends come first at the same time
END = "END"  # a job ends so free its GPUs
SUBMIT = "SUBMIT"  # a job is submitted so add it to the queue


def simulate(jobs, cluster, key, placement, recorder):
    heap = []  # events: (time, kind, seq, job)
    # seq is the counter: one per job pushed. It only stops the heap comparing Jobs for tie-breaking.. the key decides ordering (which job starts next)
    seq = itertools.count()
    queue = []  # jobs that have arrived but not started

    for job in jobs:
        heapq.heappush(heap, (job.submit, SUBMIT, next(seq), job))

    while heap:
        now = heap[0][0]  # set the sim to the current event (earliest in heap)

        # handle every event at `now` before making any decision
        while heap and heap[0][0] == now:
            _, kind, _, job = heapq.heappop(heap)
            if kind == END:
                cluster.release(job.job_id)
                recorder.on_finish(job, now)
            else:
                queue.append(job)

        # One scheduling pass: try jobs in policy order, start all that fit
        # TODO: no starvation guard yet (long jobs can wait without limit and tail waits are worse than the final design
        started = set()
        for job in sorted(queue, key=key):
            p = placement.place(cluster.free, job.gpu_demand)
            if p is None:
                # skip-ahead: the job doesn't fit (not enough free GPUs, or a small job has no single machine with room), so try the next job instead
                continue
            cluster.allocate(job.job_id, p)
            # Commit tells the policy the job really started, so it can update its memory (e.g. Round Robin moves on). Skipped jobs never get here
            placement.commit(p)
            recorder.on_start(job, now, p)
            heapq.heappush(heap, (now + job.duration_s, END, next(seq), job))
            started.add(job.job_id)

        # Keep only the jobs that didn't start; they wait for the next pass
        still_waiting = []
        for job in queue:
            if job.job_id not in started:
                still_waiting.append(job)
        queue = still_waiting

    # Safety check
    # Heap empty means nothing is running, so every GPU is free. A job still waiting can never fit the cluster at all
    assert not queue, f"{len(queue)} jobs never fit the cluster"
