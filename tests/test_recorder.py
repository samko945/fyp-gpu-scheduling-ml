"""run:
source ~/.venvs/myenv/bin/activate
python -m pytest tests/test_recorder.py -v
"""

from sim.load import Job
from sim.recorder import Recorder

JOB = Job(
    job_id="application_1_1",
    submit=10,
    duration_s=100,
    gpu_demand=2,
    vc="vc",
    user="u",
    status="Pass",
)


def test_start_then_finish():
    # check that one start followed by one finish produces the full row
    rec = Recorder()
    rec.on_start(JOB, now=15, placement={"m1": 2})
    rec.on_finish(JOB, now=115)
    assert rec.rows["application_1_1"] == {
        "submit": 10,
        "start": 15,
        "end": 115,
        "status": "Pass",
        "placement": {"m1": 2},
    }
