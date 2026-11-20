"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_placement.py -v
"""

from sim.placement import (
    BestFit,
    LeastLoaded,
    RoundRobin,
    place_best_fit,
    spread,
)

FREE = {"A": 2, "B": 3, "C": 8}


def test_best_fit_picks_tightest_machine():
    # A, B and C all fit 2 GPUs. A has the fewest free, so it wins
    assert place_best_fit(FREE, 2) == {"A": 2}


def test_best_fit_skips_machines_too_small():
    # Only C has 4 free
    assert place_best_fit(FREE, 4) == {"C": 4}


def test_spreads_across_fewest_machines_when_none_fits():
    # A 10-GPU job can never fit one machine (max 8), so it spreads. No machine has 10. Take the biggest first (C=8), then B for the rest
    assert place_best_fit(FREE, 10) == {"C": 8, "B": 2}


# Locality rule: a job that could fit on one machine must run on one machine
def test_small_job_waits_when_no_single_machine_has_room():
    # 6 GPUs free in total, but no machine has 4, so the 4-GPU job waits instead of splitting 3 + 1
    assert place_best_fit({"A": 3, "B": 3}, 4) is None


def test_8_gpu_job_waits_for_a_whole_machine():
    # 8 GPUs still fit one machine, so the job waits for an empty 8-GPU machine
    assert place_best_fit({"A": 6, "B": 6}, 8) is None


def test_returns_none_when_cluster_too_small():
    # Only 13 GPUs free in total
    assert place_best_fit(FREE, 14) is None


def test_place_returns_none_when_too_big():
    assert BestFit().place(FREE, 14) is None


# Four machines. Numeric order is m1, m2, m3, m10 (as text it would be m1, m10, m2, m3)
MACHINES = {"m1": 8, "m10": 8, "m2": 2, "m3": 8}


def test_rr_cycle_order_is_numeric():
    assert RoundRobin(MACHINES).order == ["m1", "m2", "m3", "m10"]


def test_rr_picks_machine_at_pointer_when_it_fits():
    # pointer starts at m1, which is empty, so m1 takes the job
    assert RoundRobin(MACHINES).place(MACHINES, 2) == {"m1": 2}


def test_rr_skips_full_machines_and_wraps_around():
    rr = RoundRobin(MACHINES)
    rr.pointer = 2  # start at m3
    free = {"m1": 8, "m10": 0, "m2": 2, "m3": 1}
    # m3 has 1 (too few), m10 has 0, wrap round to m1, which fits
    assert rr.place(free, 4) == {"m1": 4}


def test_rr_place_alone_does_not_move_pointer():
    # place is only a "try": the job may not start, so nothing may change
    rr = RoundRobin(MACHINES)
    before = dict(vars(rr))
    rr.place(MACHINES, 2)
    assert vars(rr) == before


def test_rr_commit_moves_pointer_after_machine_used():
    rr = RoundRobin(MACHINES)
    rr.commit({"m2": 2})
    # m2 is at position 1, so the next job starts looking at position 2 (m3)
    assert rr.order[rr.pointer] == "m3"


def test_rr_commit_wraps_after_last_machine():
    rr = RoundRobin(MACHINES)
    rr.commit({"m10": 1})
    # m10 is last in the cycle, so the pointer wraps back to m1
    assert rr.order[rr.pointer] == "m1"


def test_rr_commit_spread_job_uses_furthest_machine():
    rr = RoundRobin(MACHINES)
    rr.pointer = 2  # at m3
    # spread job on m1 and m3. Counting forward from m3: m3 is 0 steps ahead, m1 is 2 (m3 -> m10 -> m1)
    rr.commit({"m3": 8, "m1": 4})
    # so m1 is "last", and the pointer moves to the machine after it (m2)
    assert rr.order[rr.pointer] == "m2"


def test_rr_big_job_uses_shared_spread_rule():
    free = {"m1": 8, "m10": 8, "m2": 2, "m3": 3}
    assert RoundRobin(MACHINES).place(free, 12) == spread(free, 12)


def test_rr_small_job_waits_when_no_single_machine_has_room():
    # 6 GPUs free in total, but no machine has 4: Round Robin follows the same locality rule
    free = {"m1": 3, "m10": 0, "m2": 0, "m3": 3}
    assert RoundRobin(MACHINES).place(free, 4) is None


def test_ll_picks_lowest_fraction_not_most_free():
    # P: 8 GPUs, 4 in use (50% busy, 4 free). Q: 2 GPUs, 0 in use (0% busy, 2 free)
    # Most free would pick P. Least loaded picks Q
    ll = LeastLoaded({"m1": 8, "m2": 2})
    assert ll.place({"m1": 4, "m2": 2}, 1) == {"m2": 1}


def test_ll_ignores_machines_too_small():
    # m2 is idle (0% busy) but has only 2 free, so it can't take 4 GPUs
    ll = LeastLoaded({"m1": 8, "m2": 2})
    assert ll.place({"m1": 4, "m2": 2}, 4) == {"m1": 4}


def test_ll_big_job_uses_shared_spread_rule():
    free = {"m1": 8, "m10": 8, "m2": 2, "m3": 3}
    assert LeastLoaded(MACHINES).place(free, 12) == spread(free, 12)


def test_ll_small_job_waits_when_no_single_machine_has_room():
    # 6 GPUs free in total, but no machine has 4: Least Loaded follows the same locality rule
    free = {"m1": 3, "m10": 0, "m2": 0, "m3": 3}
    assert LeastLoaded(MACHINES).place(free, 4) is None
