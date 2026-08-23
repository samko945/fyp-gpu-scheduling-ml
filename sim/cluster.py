# Records which GPUs are free and which job holds which GPUs.
# Placement (placement.py) decides where a job goes; Cluster records it.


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
