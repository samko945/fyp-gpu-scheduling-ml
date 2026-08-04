# decides where a job runs
def place_best_fit(free, n):
    # Check there is enough free GPUs in the whole cluster
    if sum(free.values()) < n:
        return None

    # Pick the machine with the fewest free GPUs that still fits the job
    best_machine = None
    for m in free:
        if free[m] >= n:
            if best_machine is None or free[m] < free[best_machine]:
                best_machine = m
    if best_machine is not None:
        return {best_machine: n}

    # Else if no single machine fits.. spread across the fewest machines
    placement = {}
    remaining = n
    while remaining > 0:
        biggest = None
        for m in free:
            if m not in placement and free[m] > 0:
                if biggest is None or free[m] > free[biggest]:
                    biggest = m
        take = min(free[biggest], remaining)
        placement[biggest] = take
        remaining = remaining - take
    return placement


class Cluster:
    def __init__(self, capacity):
        self.capacity = dict(capacity)  # total GPUs per machine, never changes
        self.free = dict(capacity)  # free GPUs per machine right now
        self.held = {}  # job_id -> {machine: gpus} the job is using

    def allocate(self, job_id, placement):
        for m in placement:
            gpus = placement[m]
            assert self.free[m] >= gpus, "taking more GPUs than are free"
            self.free[m] = self.free[m] - gpus
        self.held[job_id] = placement

    def release(self, job_id):
        placement = self.held[job_id]
        for m in placement:
            gpus = placement[m]
            self.free[m] = self.free[m] + gpus
            assert (
                self.free[m] <= self.capacity[m]
            ), "more free GPUs than the machine has"
        del self.held[job_id]
