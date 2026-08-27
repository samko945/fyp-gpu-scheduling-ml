"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_placement.py -v
"""

from sim.placement import place_best_fit, BestFit

FREE = {"A": 2, "B": 3, "C": 8}


def test_best_fit_picks_tightest_machine():
    # A, B and C all fit 2 GPUs. A has the fewest free, so it wins
    assert place_best_fit(FREE, 2) == {"A": 2}


def test_best_fit_skips_machines_too_small():
    # Only C has 4 free
    assert place_best_fit(FREE, 4) == {"C": 4}


def test_spreads_across_fewest_machines_when_none_fits():
    # No machine has 10. Take the biggest first (C=8), then B for the rest
    assert place_best_fit(FREE, 10) == {"C": 8, "B": 2}


def test_returns_none_when_cluster_too_small():
    # Only 13 GPUs free in total
    assert place_best_fit(FREE, 14) is None


def test_place_returns_none_when_too_big():
    assert BestFit().place(FREE, 14) is None
