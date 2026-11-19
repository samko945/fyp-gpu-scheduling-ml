# Placement: decides which machine(s) a job runs on
# Functions here only read `free`, they never change it.
# Cluster (cluster.py) records the decision.

# The most GPUs any one machine has (dataset has 2-GPU and 8-GPU machines).
# A job needing this many or fewer could fit on one machine, a bigger job never can.
MAX_MACHINE_GPUS = 8


# Spread a job across the fewest machines: take the machine with the most free GPUs first.
def spread(free, n):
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


# Shared by every placement policy: what to do when no single machine has room right now.
#   Small job (fits one machine): wait (None) until one machine has room.
#     Its GPUs must talk to each other, which is much faster inside one machine than over the network.
#   Big job (more GPUs than any machine): it can never fit one machine, so spread it across the fewest.
def fallback(free, n):
    if n <= MAX_MACHINE_GPUS:
        return None
    return spread(free, n)


# Best fit: the machine with the fewest free GPUs that still fits the job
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

    # No single machine has room: wait if the job is small, spread it if it's big
    return fallback(free, n)


class BestFit:
    def place(self, free, n):
        return place_best_fit(free, n)

    def commit(self, placement):
        pass
