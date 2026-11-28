"""Data models for clips after boundary optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

from analysis.clip_models import ClipCandidate


@dataclass(frozen=True)
class RefinedClip:
    """A candidate with its final start and end times.

    start and end are the final times used for cutting. The AI's original times
    stay available through the candidate.
    """

    candidate: ClipCandidate
    start: float
    end: float
    adjustments: Tuple[str, ...] = ()
    start_on_boundary: bool = True
    end_on_boundary: bool = True

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def original_start(self) -> float:
        return self.candidate.start

    @property
    def original_end(self) -> float:
        return self.candidate.end

    @property
    def title(self) -> str:
        return self.candidate.title

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "adjustments": list(self.adjustments),
            "start_on_boundary": self.start_on_boundary,
            "end_on_boundary": self.end_on_boundary,
            "candidate": self.candidate.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RefinedClip":
        """Rebuild a clip. Raises KeyError, TypeError, or ValueError if malformed."""
        start = float(data["start"])
        end = float(data["end"])
        if end <= start:
            raise ValueError("end must be greater than start")
        return cls(
            candidate=ClipCandidate.from_dict(data["candidate"]),
            start=start,
            end=end,
            adjustments=tuple(str(x) for x in data.get("adjustments", [])),
            start_on_boundary=bool(data.get("start_on_boundary", True)),
            end_on_boundary=bool(data.get("end_on_boundary", True)),
        )


@dataclass(frozen=True)
class RejectedClip:
    """A candidate that could not be turned into a valid clip."""

    candidate: ClipCandidate
    reason: str