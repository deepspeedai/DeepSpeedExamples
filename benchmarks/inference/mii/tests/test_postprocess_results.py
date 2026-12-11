import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from postprocess_results import ResponseDetails, get_summary


@pytest.mark.parametrize(
    "intervals, clients, expected",
    [
        ([(0, 2), (1, 3), (2, 4), (3, 5)], 2, 4 / 5),
        ([(4, 5), (0, 1), (2, 3)], 1, 3 / 5),
    ],
)
def test_query_throughput_uses_full_request_window(intervals, clients, expected):
    responses = [
        ResponseDetails(["token"], "prompt", start, end, 0, [])
        for start, end in intervals
    ]
    summary = get_summary({"num_clients": clients, "model": "unused"}, responses)
    assert summary.throughput == pytest.approx(expected)
