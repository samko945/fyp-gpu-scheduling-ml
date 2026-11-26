# Ordering: decides which waiting job starts next
# Each policy is a key function: job -> tuple. The waiting queue is sorted by it, smallest first. Tuples compare item by item, so later items only matter when the earlier ones are equal.

from model.rf import job_row, predict_one


# shared tie-break for every policy: submit time, then job ID order
def tie_break(job):
    return (job.submit, job.rm_epoch, job.counter)


# FCFS: earliest submit first. Its own key is submit, so it's just the tie-break
def fcfs_key(job):
    return tie_break(job)


# SJF-oracle: shortest real duration first. Uses the true duration, which a real scheduler can't know, so it's the upper bound for ML-only
def sjf_oracle_key(job):
    # (x,) is a one-item tuple (+) joins tuples
    return (job.duration_s,) + tie_break(job)


# ML-only: like SJF, but sorts by each job's estimated duration, not its true one.
# estimates = {job_id: estimated seconds}, from a predictor (Learned model or VC median baseline).
#
# Why a function inside a function: simulate calls key(job) with only the job, but the estimates live in a separate dict. make_ml_key(estimates) returns ml_key, which takes just a job but still remembers the dict.
def make_ml_key(estimates):
    def ml_key(job):
        # this job's estimate, then the usual tie-break(every job in the same VC gets the same estimate)
        return (estimates[job.job_id],) + tie_break(job)

    return ml_key


# ML-only with history: like make_ml_key, but the estimate is made inside the run, from that run's history.
# The recorder keeps the history (sim/recorder.py), so the RF only sees jobs that finished in THIS run.
# The estimate is made the first time the job is sorted (the pass at its submit) and then kept.
# A fresh key per run, together with that run's Recorder.
def make_rf_history_key(rf, vcs, recorder):
    # TODO: estimate fixed at submit, not updated as more jobs finish while it waits
    estimates = {}  # job_id -> estimate in seconds, made once

    def key(job):
        if job.job_id not in estimates:
            estimates[job.job_id] = predict_one(
                rf, job_row(job, vcs, recorder.snapshot(job))
            )
        return (estimates[job.job_id],) + tie_break(job)

    return key
