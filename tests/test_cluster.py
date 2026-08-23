"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_cluster.py -v
"""

from sim.cluster import Cluster
from sim.placement import place_best_fit

FREE = {"A": 2, "B": 3, "C": 8}


def test_allocate_takes_gpus_and_records_job():
    c = Cluster(FREE)
    c.allocate("j1", {"C": 8, "B": 2})
    assert c.free == {"A": 2, "B": 1, "C": 0}
    assert c.held == {"j1": {"C": 8, "B": 2}}


def test_release_returns_cluster_to_start():
    c = Cluster(FREE)
    c.allocate("j1", place_best_fit(c.free, 10))
    c.release("j1")
    assert c.free == FREE
    assert c.held == {}
    assert c.capacity == FREE
