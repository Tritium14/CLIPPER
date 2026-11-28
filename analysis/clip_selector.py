"""Chooses which scored clips to export."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from analysis.clip_scorer import ScoredClip, assign_ranks
from config import SelectionConfig


@dataclass
class SelectionResult:
    selected: List[ScoredClip]
    below_min_score: List[ScoredClip] = field(default_factory=list)
    over_limit: List[ScoredClip] = field(default_factory=list)


def select_clips(scored: List[ScoredClip], selection: SelectionConfig) -> SelectionResult:
    """Keep clips at or above min_score, then the best num_clips of those.

    Weak clips are never chosen to fill the quota: fewer clips are returned if
    fewer meet the threshold.
    """
    ranked = assign_ranks(list(scored))
    eligible = [item for item in ranked if item.score >= selection.min_score]
    below = [item for item in ranked if item.score < selection.min_score]
    return SelectionResult(
        selected=assign_ranks(eligible[: selection.num_clips]),
        below_min_score=below,
        over_limit=eligible[selection.num_clips :],
    )