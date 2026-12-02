# Ordering: decides which waiting job starts next
# Each policy is a key function: job -> tuple. The waiting queue is sorted by it, smallest first. Tuples compare item by item, so later items only matter when the earlier ones are equal.

import math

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
# The recorder keeps the history (sim/recorder.py), so the model only sees jobs that finished in THIS run.
# The estimate is made the first time the job is sorted (the pass at its submit) and then kept.
# A fresh key per run, together with that run's Recorder.
# predict(model, row) -> seconds: predict_one for the RF (default), mlp_predict_one for the MLP (model/mlp.py).
def make_history_key(model, vcs, recorder, predict=predict_one):
    # TODO: estimate fixed at submit, not updated as more jobs finish while it waits
    estimates = {}  # job_id -> estimate in seconds, made once

    def key(job):
        if job.job_id not in estimates:
            estimates[job.job_id] = predict(
                model, job_row(job, vcs, recorder.snapshot(job))
            )
        return (estimates[job.job_id],) + tie_break(job)

    return key


# Hybrid: the RF orders jobs it is confident about, a simple rule handles the rest.
# Confident = this user has at least MIN_HISTORY finished jobs in this VC in this run (hist_n).
# Below that, the RF has little to go on for this user, so the job takes the fallback branch.
# Threshold fixed at 5 before running (not tuned on validation).
# experiments/threshold_sweep.py shows how sensitive the hybrids are to it.
MIN_HISTORY = 5


# Which branch a job takes, worked out once from its submit-time snapshot and stored in the recorder for reporting
def hybrid_branch(job, recorder, threshold):
    snap = recorder.snapshot(job)
    branch = "ML" if snap["hist_n"] >= threshold else "fallback"
    recorder.branches[job.job_id] = branch
    return branch, snap


# Hybrid-E (fallback to Estimate): every job gets an estimate and one SJF order.
#   confident: RF estimate (same as ML-only RF + history)
#   fallback: the VC's average duration so far (geometric mean of finished jobs, global if the VC has none)
def make_hybrid_e_key(model, vcs, recorder, threshold=MIN_HISTORY):
    estimates = {}

    def key(job):
        if job.job_id not in estimates:
            branch, snap = hybrid_branch(job, recorder, threshold)
            if branch == "ML":
                estimates[job.job_id] = predict_one(model, job_row(job, vcs, snap))
            elif math.isnan(snap["vc_mean_log"]):
                # nothing has finished yet in the whole run (first jobs only): no estimate, so wait behind the rest
                estimates[job.job_id] = math.inf
            else:
                estimates[job.job_id] = math.exp(snap["vc_mean_log"])
        return (estimates[job.job_id],) + tie_break(job)

    return key


# Hybrid-S (fallback to Scheduler): two groups, confident jobs first.
#   group 0 = confident jobs: shortest RF estimate first
#   group 1 = fallback jobs: oldest first (all get estimate 0, so submit time decides)
# Group 0 always sorts before group 1. A fallback job starts only if no confident job is waiting, or none fits.
def make_hybrid_s_key(model, vcs, recorder, threshold=MIN_HISTORY, predict=predict_one):
    heads = {}  # job_id -> (group, estimate)

    def key(job):
        if job.job_id not in heads:
            branch, snap = hybrid_branch(job, recorder, threshold)
            if branch == "ML":
                heads[job.job_id] = (0, predict(model, job_row(job, vcs, snap)))
            else:
                heads[job.job_id] = (1, 0.0)
        return heads[job.job_id] + tie_break(job)

    return key
