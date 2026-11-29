# Recorder: the main event loop in simulate tells it when each job starts and ends
# It only stores raw rows ... metrics are computed from them afterwards so changing a metric never means re-running a simulation.
# It also keeps this run's history (jobs finished so far), which the ML schedulers read (sim/ordering.py, make_rf_history_key).

from model.history import History


class Recorder:
    def __init__(self):
        self.rows = {}  # job_id : {"submit", "start", "end", "placement"}
        self.history = (
            History()
        )  # jobs finished in THIS run, so ML never sees a result before it exists
        self.snapshots = (
            {}
        )  # job_id -> its history features, taken when it was submitted
        self.branches = (
            {}
        )  # job_id -> "ML" or "fallback", set by the hybrid keys (sim/ordering.py)

    def on_start(self, job, now, placement):
        self.rows[job.job_id] = {
            "submit": job.submit,
            "start": now,
            "end": None,  # later updated by on_finish
            "status": job.status,  # Pass / Failed / Killed, for the Pass-only metrics
            "placement": dict(
                placement
            ),  # copy, so later changes to placement don't leak in
        }

    def on_finish(self, job, now):
        self.rows[job.job_id]["end"] = now
        self.history.add(job.user, job.vc, job.duration_s)

    # A job's history features, frozen the first time they're asked for.
    # The engine first sorts a job in the pass at its submit time, after every finish at that time,
    # so this is exactly "jobs finished in this run by its submit" (end <= submit).
    def snapshot(self, job):
        if job.job_id not in self.snapshots:
            self.snapshots[job.job_id] = self.history.features(job.user, job.vc)
        return self.snapshots[job.job_id]
