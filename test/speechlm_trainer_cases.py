"""SpeechLM training schedules shared by the ESPnet2 and ESPnet3 trainer tests."""

import pytest

# With save_interval=2, each interval is (start step, number of steps).
STEP_INTERVALS = [
    pytest.param(4, 5, [(4, 1)], [5], id="resume-partial"),
    pytest.param(0, 5, [(0, 2), (2, 2), (4, 1)], [2, 4, 5], id="fresh-partial"),
    pytest.param(0, 4, [(0, 2), (2, 2)], [2, 4], id="divisible"),
    pytest.param(5, 5, [], [], id="at-limit"),
]
