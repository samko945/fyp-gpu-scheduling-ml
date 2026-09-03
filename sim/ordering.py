# Ordering: decides which waiting job starts next
# Each policy is a key function: job -> tuple. The waiting queue is sorted by it, smallest first. Tuples compare item by item, so later items only matter when the earlier ones are equal.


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
