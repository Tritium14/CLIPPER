"""Validates clip durations against the configured limits.

Used by the boundary optimizer now, and again before rendering and before export
so that no exported clip can exceed the absolute maximum.
"""

from __future__ import annotations

from dataclasses import dataclass

from config import DurationConfig
from optimization.optimization_errors import DurationError

DURATION_EPSILON = 0.001  # tolerance for floating-point and rounding noise

STATUS_OK = "ok"
STATUS_OVER_PREFERRED = "over_preferred"  # exportable, but longer than preferred
STATUS_TOO_SHORT = "too_short"
STATUS_OVER_ABSOLUTE = "over_absolute"
STATUS_INVALID = "invalid"  # end is not after start


@dataclass(frozen=True)
class DurationCheck:
    """Result of checking one clip duration."""

    duration: float
    status: str

    @property
    def is_exportable(self) -> bool:
        """True if the clip may be rendered and exported."""
        return self.status in (STATUS_OK, STATUS_OVER_PREFERRED)

    def describe(self) -> str:
        return f"{self.duration:.1f}s ({self.status})"


def check_duration(start: float, end: float, durations: DurationConfig) -> DurationCheck:
    """Classify the duration of a clip running from start to end (seconds)."""
    duration = end - start
    if duration <= 0:
        return DurationCheck(duration, STATUS_INVALID)
    if duration > durations.absolute_max_seconds + DURATION_EPSILON:
        return DurationCheck(duration, STATUS_OVER_ABSOLUTE)
    if duration < durations.min_seconds - DURATION_EPSILON:
        return DurationCheck(duration, STATUS_TOO_SHORT)
    if duration > durations.preferred_max_seconds + DURATION_EPSILON:
        return DurationCheck(duration, STATUS_OVER_PREFERRED)
    return DurationCheck(duration, STATUS_OK)


def require_exportable_duration(start: float, end: float, durations: DurationConfig) -> float:
    """Return the duration, or raise if the clip may not be exported.

    Raises:
        DurationError: if the clip is invalid, too short, or longer than the
            absolute maximum.
    """
    check = check_duration(start, end, durations)
    if not check.is_exportable:
        raise DurationError(
            f"Clip {start:.1f}-{end:.1f}s is not exportable: {check.describe()}; "
            f"allowed {durations.min_seconds:.0f}-{durations.absolute_max_seconds:.0f}s."
        )
    return check.duration