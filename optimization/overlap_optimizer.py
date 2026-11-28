"""Detects and resolves overlapping clips (pure Python, no AI).

Overlap ratio = overlapping seconds / duration of the shorter clip.
A pair is redundant when the ratio is above selection.overlap_threshold.

For a redundant pair the better-scored clip is kept. The two clips are merged
instead only when merging is allowed, neither contains the other, their scores
are within selection.merge_score_margin, and the union fits the preferred
maximum duration. A merged clip spans both ranges and averages their component
scores, so merging never inflates a score.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple

from analysis.clip_models import SCORE_COMPONENTS
from analysis.clip_scorer import ScoredClip, assign_ranks, calculate_score
from config import AppConfig
from input.timestamp_utils import format_timestamp
from optimization.duration_validator import STATUS_OK, check_duration
from optimization.refined_clip import RefinedClip

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OverlapDecision:
    """What happened to one redundant pair."""

    action: str  # "removed" or "merged"
    ratio: float
    kept: str  # time span of the surviving clip
    other: str  # time span of the removed or merged-in clip
    detail: str


@dataclass
class OverlapResult:
    clips: List[ScoredClip]
    decisions: List[OverlapDecision] = field(default_factory=list)


def overlap_seconds(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Seconds shared by two time ranges (0 if they do not overlap)."""
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def overlap_ratio(a: RefinedClip, b: RefinedClip) -> float:
    """Overlap as a fraction of the shorter clip's duration (0.0 to 1.0)."""
    shorter = min(a.duration, b.duration)
    if shorter <= 0:
        return 0.0
    return overlap_seconds(a.start, a.end, b.start, b.end) / shorter


def _span(clip: RefinedClip) -> str:
    return f"{format_timestamp(clip.start)}-{format_timestamp(clip.end)}"


def _contains(outer: RefinedClip, inner: RefinedClip) -> bool:
    return outer.start <= inner.start and outer.end >= inner.end


def _can_merge(a: ScoredClip, b: ScoredClip, config: AppConfig) -> bool:
    selection = config.selection
    if not selection.allow_merge:
        return False
    if abs(a.score - b.score) > selection.merge_score_margin:
        return False
    if _contains(a.clip, b.clip) or _contains(b.clip, a.clip):
        return False
    union = check_duration(min(a.clip.start, b.clip.start), max(a.clip.end, b.clip.end), config.durations)
    return union.status == STATUS_OK


def _merge(better: ScoredClip, other: ScoredClip, config: AppConfig) -> ScoredClip:
    a, b = better.clip, other.clip
    scores = {
        name: round((better.components[name] + other.components[name]) / 2.0, 2)
        for name in SCORE_COMPONENTS
    }
    missing = tuple(
        name
        for name in SCORE_COMPONENTS
        if name in a.candidate.missing_components and name in b.candidate.missing_components
    )
    candidate = replace(
        a.candidate,
        scores=scores,
        start=min(a.candidate.start, b.candidate.start),
        end=max(a.candidate.end, b.candidate.end),
        missing_components=missing,
    )
    first = a if a.start <= b.start else b
    last = a if a.end >= b.end else b
    merged = RefinedClip(
        candidate=candidate,
        start=first.start,
        end=last.end,
        adjustments=a.adjustments + (f"merged with overlapping clip at {_span(b)}",),
        start_on_boundary=first.start_on_boundary,
        end_on_boundary=last.end_on_boundary,
    )
    return ScoredClip(merged, calculate_score(scores, config.scoring_weights))


def _find_redundant_pair(pool: List[ScoredClip], threshold: float) -> Optional[Tuple[int, int, float]]:
    """First pair (in rank order) whose overlap ratio is above the threshold."""
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            ratio = overlap_ratio(pool[i].clip, pool[j].clip)
            if ratio > threshold:
                return i, j, ratio
    return None


def resolve_overlaps(scored: List[ScoredClip], config: AppConfig) -> OverlapResult:
    """Remove or merge redundant clips until no pair overlaps above the threshold."""
    threshold = config.selection.overlap_threshold
    pool = assign_ranks(list(scored))
    decisions: List[OverlapDecision] = []

    while True:
        pair = _find_redundant_pair(pool, threshold)
        if pair is None:
            break
        i, j, ratio = pair
        better, other = pool[i], pool[j]
        rest = [item for index, item in enumerate(pool) if index not in (i, j)]
        if _can_merge(better, other, config):
            merged = _merge(better, other, config)
            pool = rest + [merged]
            decisions.append(
                OverlapDecision(
                    "merged", ratio, _span(merged.clip), _span(other.clip),
                    f"scores {better.score:.0f} and {other.score:.0f} are close and the union fits",
                )
            )
        else:
            pool = rest + [better]
            decisions.append(
                OverlapDecision(
                    "removed", ratio, _span(better.clip), _span(other.clip),
                    f"overlaps the better clip (score {other.score:.0f} vs {better.score:.0f})",
                )
            )
        pool = assign_ranks(pool)

    logger.info("Overlap optimization: %d clip(s) remain after %d decision(s).", len(pool), len(decisions))
    return OverlapResult(clips=pool, decisions=decisions)