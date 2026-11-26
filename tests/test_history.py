"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_history.py -v
"""

import math

import pandas as pd

from model.history import History, replay_features


# Make a table of jobs from (job_id, user, vc, submit, end) rows. Times are "HH:MM:SS" on one day.
# duration_s is end - submit (no waiting), which is enough for these tests.
def make_jobs(rows):
    data = []
    for job_id, user, vc, submit, end in rows:
        s = pd.Timestamp("2017-10-18 " + submit)
        e = pd.Timestamp("2017-10-18 " + end)
        data.append(
            {
                "job_id": job_id,
                "user": user,
                "vc": vc,
                "submitted_time": s,
                "philly_last_end_time": e,
                "duration_s": (e - s).total_seconds(),
            }
        )
    return pd.DataFrame(data).set_index("job_id", drop=False)


# Real leakage example from the trace: _1633 and _1634 are still running when _1635 is submitted, so _1635 has no history
def test_running_jobs_are_not_history():
    jobs = make_jobs(
        [
            ("_1633", "u", "A", "23:14:48", "23:46:51"),
            ("_1634", "u", "A", "23:14:52", "23:47:06"),
            ("_1635", "u", "A", "23:14:56", "23:45:14"),
        ]
    )
    h = replay_features(jobs)
    assert h.loc["_1635", "hist_n"] == 0
    assert h.loc["_1635", "hist_level"] == "none"


# A job that ended in the same second as the submit counts (end <= submit)
def test_same_second_counts():
    jobs = make_jobs(
        [
            ("a", "u", "A", "10:00:00", "10:00:10"),
            ("b", "u", "A", "10:00:10", "10:05:00"),
        ]
    )
    h = replay_features(jobs)
    assert h.loc["b", "hist_n"] == 1
    assert h.loc["b", "hist_mean_log"] == math.log(10)


# Mean and last use only finished jobs, and "last" means last to finish
def test_mean_and_last():
    history = History()
    history.add("u", "A", 5)
    history.add("u", "A", 10)
    history.add("u", "A", 60)
    f = history.features("u", "A")
    assert f["hist_n"] == 3
    assert math.isclose(
        f["hist_mean_log"], (math.log(5) + math.log(10) + math.log(60)) / 3
    )
    assert f["hist_last_log"] == math.log(60)


# No (user, VC) history -> VC mean -> overall mean (average of every job that has finished so far), so every job gets a value (even a new user or a new VC)
def test_fallback_levels():
    history = History()
    history.add("u1", "A", 10)
    new_user = history.features("u2", "A")
    assert (new_user["hist_level"], new_user["hist_n"]) == ("vc", 0)
    assert new_user["hist_mean_log"] == math.log(10)
    new_vc = history.features("u3", "B")
    assert new_vc["hist_level"] == "global"
    assert new_vc["vc_mean_log"] == math.log(10)
    assert History().features("u", "A")["hist_level"] == "none"


# The same user in another VC is a different group (a user can run different work in each VC)
def test_other_vc_is_not_user_history():
    history = History()
    history.add("u", "A", 10)
    assert history.features("u", "B")["hist_n"] == 0


# Changing a job's duration must not change the features of jobs submitted while it ran (no leakage)
def test_no_leakage_from_running_jobs():
    rows = [
        ("a", "u", "A", "10:00:00", "10:00:10"),
        ("b", "u", "A", "10:01:00", "10:30:00"),
        ("c", "u", "A", "10:02:00", "10:03:00"),  # submitted while b runs
    ]
    before = replay_features(make_jobs(rows))
    rows[1] = ("b", "u", "A", "10:01:00", "11:59:00")
    after = replay_features(make_jobs(rows))
    pd.testing.assert_frame_equal(before, after)
