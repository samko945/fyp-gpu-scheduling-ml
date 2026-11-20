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


# machine IDs are compared as numbers, so m2 comes before m10 (as text, "m10" < "m2").
def machine_number(m):
    return int(m[1:])


# Best fit: the machine with the fewest free GPUs that still fits the job
def place_best_fit(free, n):
    # Check there is enough free GPUs in the whole cluster
    if sum(free.values()) < n:
        return None

    # pick the machine with the fewest free GPUs that still fits the job
    best_machine = None
    for m in free:
        if free[m] >= n:
            if best_machine is None or free[m] < free[best_machine]:
                best_machine = m
    if best_machine is not None:
        return {best_machine: n}

    # No single machine has room. Wait if the job is small or spread it if it's big
    return fallback(free, n)


# Every placement policy has the same two methods, so the simulator can use any of them.
#   place(free, n): read-only, returns {machine: gpus}, or None if the job doesn't fit.
#   commit(placement): called only when the job really starts; the one place a policy may update its memory.
class PlacementPolicy:
    def place(self, free, n):
        raise NotImplementedError("each policy writes its own place")

    # Default: nothing to remember. Only Round Robin overrides this.
    def commit(self, placement):
        pass


class BestFit(PlacementPolicy):
    def place(self, free, n):
        return place_best_fit(free, n)


# Round Robin (as "next fit"): take turns around the machines.
# Starting from the pointer, walk forward (wrapping round) and take the first machine that fits.
# The pointer remembers where the last job went, so the next job starts looking after it.
class RoundRobin(PlacementPolicy):
    def __init__(self, machines):
        # Cycle order: machines sorted by number (m0, m1, m2, ..., m10), worked out once here
        self.order = sorted(machines, key=machine_number)
        self.position = {
            m: i for i, m in enumerate(self.order)
        }  # machine -> its place in the order
        self.pointer = 0  # position of the next machine to try

    def place(self, free, n):
        if sum(free.values()) < n:
            return None

        # walk once round the machines, starting at the pointer
        for step in range(len(self.order)):
            m = self.order[(self.pointer + step) % len(self.order)]
            if free[m] >= n:
                return {m: n}

        # No single machine has room: the same rule as every other policy (wait if small, spread if big)
        return fallback(free, n)

    def commit(self, placement):
        # Move the pointer to just after the last machine used.
        # "Last" = the one furthest ahead of the pointer, counting forward with wrap-around.
        size = len(self.order)
        furthest = None
        furthest_distance = -1
        for m in placement:
            distance = (
                self.position[m] - self.pointer
            ) % size  # steps forward from the pointer
            if distance > furthest_distance:
                furthest = m
                furthest_distance = distance
        self.pointer = (self.position[furthest] + 1) % size


# Least Loaded: the machine with the smallest fraction of its GPUs in use.
# Uses a fraction, not "most free GPUs", so 2-GPU and 8-GPU machines are treated equally.
class LeastLoaded(PlacementPolicy):
    def __init__(self, machines):
        self.capacity = dict(machines)  # total GPUs per machine

    def place(self, free, n):
        if sum(free.values()) < n:
            return None

        best_machine = None
        best_load = None
        for m in free:
            if free[m] >= n:
                # fraction of GPUs in use
                load = (self.capacity[m] - free[m]) / self.capacity[m]
                # Lower load wins. Ties (common: every idle machine has load 0) go to the lowest machine number
                if (
                    best_machine is None
                    or load < best_load
                    or (
                        load == best_load
                        and machine_number(m) < machine_number(best_machine)
                    )
                ):
                    best_machine = m
                    best_load = load
        if best_machine is not None:
            return {best_machine: n}

        # No single machine has room: the same rule as every other policy (wait if small, spread if big)
        return fallback(free, n)
