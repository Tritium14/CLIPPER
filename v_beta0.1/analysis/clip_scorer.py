"""Calculates the final weighted 0-100 score for each clip.

The AI rates six components (0-100). Python combines them with the configured
weights (normalized to sum to 1). No other adjustments are applied.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List

from analysis.clip_models import SCORE_COMPONENTS
from config import ScoringWeights
from optimization.refined_clip import RefinedClip


@dataclass(frozen=True)
class ScoredClip:
    """A refined clip with its final score and rank (1 = best)."""

    clip: RefinedClip
    score: float
    rank: int = 0

    @property
    def components(self) -> Dict[str, float]:
        return self.clip.candidate.scores

    def to_dict(self) -> Dict[str, Any]:
        return {"rank": self.rank, "score": round(self.score, 2), "clip": self.clip.to_dict()}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ScoredClip":
        """Rebuild a scored clip. Raises KeyError, TypeError, or ValueError if malformed."""
        return cls(
            clip=RefinedClip.from_dict(data["clip"]),
            score=float(data["score"]),
            rank=int(data.get("rank", 0)),
        )


def calculate_score(components: Dict[str, float], weights: ScoringWeights) -> float:
    """Weighted average of the six components, rounded to 2 decimals (0-100)."""
    normalized = weights.normalized()
    total = sum(normalized[name] * components[name] for name in SCORE_COMPONENTS)
    return round(min(max(total, 0.0), 100.0), 2)


def _rank_key(item: ScoredClip):
    return (-item.score, -item.components.get("hook_strength", 0.0), item.clip.start)


def assign_ranks(scored: List[ScoredClip]) -> List[ScoredClip]:
    """Sort by score (ties: hook strength, then earlier start) and number them from 1."""
    ordered = sorted(scored, key=_rank_key)
    return [replace(item, rank=position) for position, item in enumerate(ordered, start=1)]


def score_clips(clips: List[RefinedClip], weights: ScoringWeights) -> List[ScoredClip]:
    """Score every clip and return them ranked, best first."""
    scored = [ScoredClip(clip, calculate_score(clip.candidate.scores, weights)) for clip in clips]
    return assign_ranks(scored)