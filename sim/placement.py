# Placement: decides which machine(s) a job runs on
# Functions here only read `free`, they never change it.
# Cluster (cluster.py) records the decision.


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


class BestFit:
    def place(self, free, n):
        return place_best_fit(free, n)

    def commit(self, placement):
        pass
