"""Tests for optimization/duration_validator.py."""

import pytest

from config import DurationConfig
from optimization.duration_validator import (
    STATUS_INVALID,
    STATUS_OK,
    STATUS_OVER_ABSOLUTE,
    STATUS_OVER_PREFERRED,
    STATUS_TOO_SHORT,
    check_duration,
    require_exportable_duration,
)
from optimization.optimization_errors import DurationError

D = DurationConfig()  # 20 / 180 / 200


@pytest.mark.parametrize(
    "start,end,status",
    [
        (0, 100, STATUS_OK),
        (0, 20, STATUS_OK),
        (0, 180, STATUS_OK),
        (0, 10, STATUS_TOO_SHORT),
        (0, 190, STATUS_OVER_PREFERRED),
        (0, 200, STATUS_OVER_PREFERRED),
        (0, 201, STATUS_OVER_ABSOLUTE),
        (5, 5, STATUS_INVALID),
        (10, 5, STATUS_INVALID),
        (0, 180.0005, STATUS_OK),
        (0, 200.0005, STATUS_OVER_PREFERRED),
    ],
)
def test_check_duration(start, end, status):
    assert check_duration(start, end, D).status == status


def test_exportable_flag():
    assert check_duration(0, 100, D).is_exportable
    assert check_duration(0, 190, D).is_exportable
    assert not check_duration(0, 10, D).is_exportable
    assert not check_duration(0, 201, D).is_exportable


def test_require_exportable_duration():
    assert require_exportable_duration(10, 70, D) == pytest.approx(60.0)
    assert require_exportable_duration(0, 195, D) == pytest.approx(195.0)
    with pytest.raises(DurationError):
        require_exportable_duration(0, 10, D)
    with pytest.raises(DurationError):
        require_exportable_duration(0, 250, D)
    with pytest.raises(DurationError):
        require_exportable_duration(30, 30, D)