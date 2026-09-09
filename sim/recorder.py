# Recorder: the loop tells it when each job starts and ends
# It only stores raw rows ... metrics are computed from them afterwards
# so changing a metric never means re-running a simulation.


class Recorder:
    def __init__(self):
        self.rows = {}  # job_id : {"submit", "start", "end", "placement"}

    def on_start(self, job, now, placement):
        self.rows[job.job_id] = {
            "submit": job.submit,
            "start": now,
            "end": None,  # later updated by on_finish
            "placement": dict(
                placement
            ),  # copy, so later changes to placement don't leak in
        }

    def on_finish(self, job, now):
        self.rows[job.job_id]["end"] = now
