import pytest

from forcetrace.policy import decide
from forcetrace.storage import LABELS


@pytest.mark.parametrize(
    ("values", "points", "expected"),
    [
        ([0, 0, 0.30, 0.28, 0.42], 15, "family"),
        ([0, 0, 0.25, 0.25, 0.5], 15, "review"),
        ([0, 0, 0.4, 0.4, 0.2], 15, "family"),
        ([0.125, 0.25, 0.0, 0.625, 0], 15, "fine"),
        ([0, 0, 0.375, 0.625, 0], 15, "fine"),
        ([0, 0.375, 0, 0, 0.625], 5, "preliminary"),
        ([0, 0.49, 0, 0, 0.51], 5, "need_more"),
    ],
)
def test_hierarchy_and_exact_boundaries(values, points, expected):
    decision = decide(dict(zip(LABELS, values)), points, expand=0.25, fine=0.25)
    assert decision["level"] == expected


def test_decimal_gap_equal_to_cutoff_is_inclusive():
    scores = dict(zip(LABELS, [0.6, 0.3, 0.1, 0.0, 0.0]))
    assert decide(scores, 5)["level"] == "preliminary"
    scores = dict(zip(LABELS, [0.59, 0.29, 0.12, 0.0, 0.0]))
    assert decide(scores, 15)["level"] == "fine"
    scores = dict(zip(LABELS, [0.57, 0.27, 0.16, 0.0, 0.0]))
    assert decide(scores, 5)["level"] == "preliminary"
