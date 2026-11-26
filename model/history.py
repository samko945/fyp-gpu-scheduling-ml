import math

import pandas as pd

# History features: what a user's past jobs say about their next one.
# A job only learns from jobs that had FINISHED by its submit (end <= submit), so nothing leaks..
#
# One History class, used in two places:
#   - training (replay_features below): fed the real trace's end times
#   - simulation (sim/recorder.py): fed each run's own end times, so a scheduler only knows what finished in ITS run


# Running totals of finished jobs: count, sum and last log-duration, per (user, VC), per VC and overall.
class History:
    def __init__(self):
        self.totals = (
            {}
        )  # group -> {"count", "sum", "last"} of its finished jobs' log-durations

    # A job finished: add it to its (user, VC), its VC and the overall totals
    def add(self, user, vc, duration_s):
        x = math.log(duration_s)  # log, so one very long job can't swamp the mean
        for group in [("user", user, vc), ("vc", vc), ("all",)]:
            if group not in self.totals:
                self.totals[group] = {"count": 0, "sum": 0.0, "last": 0.0}
            t = self.totals[group]
            t["count"] += 1
            t["sum"] += x
            t["last"] = x

    # The features for a job submitted now, from the jobs finished so far
    def features(self, user, vc):
        u = self.totals.get(
            ("user", user, vc)
        )  # None if the group has no finished jobs yet
        v = self.totals.get(("vc", vc))
        a = self.totals.get(("all",))

        # Fallback when the user has no history: VC mean, else overall mean, else nothing yet
        if v:
            fallback = v["sum"] / v["count"]
            level = "vc"
        elif a:
            fallback = a["sum"] / a["count"]
            level = "global"
        else:
            fallback = math.nan  # nothing has finished yet; the RF handles NaN
            level = "none"

        if u:
            return {
                "hist_n": u["count"],  # Hybrid confidence count
                "hist_mean_log": u["sum"] / u["count"],
                "hist_last_log": u["last"],
                "vc_mean_log": fallback,  # Hybrid-E's fallback
                "hist_level": "user",
            }
        return {
            "hist_n": 0,  # 0 tells the RF the two values below are borrowed
            "hist_mean_log": fallback,
            "hist_last_log": fallback,
            "vc_mean_log": fallback,
            "hist_level": level,
        }


# Training features: replay the real trace in time order, like the engine but with Philly's real times.
# Every job gives two events: its END (add it to the history) and its SUBMIT (read its features).
# At the same time "END" sorts before "SUBMIT" (as in sim/engine.py), so a job ending at a submit counts: end <= submit.
# Returns one row per job, same index as df.
def replay_features(df):
    # A job must end after its submit, or it would count as its own history (END sorts before SUBMIT)
    assert (df["philly_last_end_time"] > df["submitted_time"]).all()

    events = []
    for job in df.itertuples():
        events.append((job.philly_last_end_time, "END", job))
        events.append((job.submitted_time, "SUBMIT", job))
    # by time, then END before SUBMIT
    events.sort(key=lambda event: (event[0], event[1]))

    history = History()
    features = {}
    for _time, kind, job in events:
        if kind == "END":
            history.add(job.user, job.vc, job.duration_s)
        else:
            features[job.Index] = history.features(job.user, job.vc)
    return pd.DataFrame.from_dict(features, orient="index").loc[df.index]
