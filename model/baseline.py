from model.split import train_rows


# Median baseline: estimate each job's duration based on its VC's median value.
# Learns from training rows only, then gives an estimate for every job.
# Returns {job_id: estimate in seconds}.
# Used for:
#   - the baseline the RF must beat
#   - Hybrid-E's fallback estimate
# TODO: estimate only for now. Later add decided_by (ml, fallback or none: what decided the job's order) and fallback_level (user, VC or global history used).
def median_estimates(df, cutoff):
    train_df = train_rows(df, cutoff)  # dataframe of training rows

    # one median per VC, and a global one as fallback
    vc_median = train_df.groupby("vc")["duration_s"].median()
    global_median = train_df["duration_s"].median()

    # look up each job's VC
    vcs = df["vc"]
    estimates = vcs.map(vc_median)  # VC -> its median (NaN if VC has no training jobs)
    estimates = estimates.fillna(global_median)  # NaN -> global median

    return dict(zip(df["job_id"], estimates))
