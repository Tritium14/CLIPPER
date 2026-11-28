"""Formats the selection results as readable text."""

from __future__ import annotations

from typing import List

from analysis.clip_scorer import ScoredClip
from input.timestamp_utils import format_timestamp
from optimization.overlap_optimizer import OverlapDecision


def format_ranking(selected: List[ScoredClip]) -> str:
    """Table of selected clips with their score and main components."""
    lines = [f"{'#':>3} {'Score':>5}  {'Final time':<17} {'Len':>5}  {'Int':>3} {'Hook':>4} {'Ctx':>3}  Title"]
    for item in selected:
        clip = item.clip
        span = f"{format_timestamp(clip.start)}-{format_timestamp(clip.end)}"
        title = clip.title if len(clip.title) <= 50 else clip.title[:47] + "..."
        c = item.components
        lines.append(
            f"{item.rank:>3} {item.score:>5.1f}  {span:<17} {clip.duration:>4.0f}s  "
            f"{c['interestingness']:>3.0f} {c['hook_strength']:>4.0f} {c['context_completeness']:>3.0f}  {title}"
        )
    return "\n".join(lines)


def format_overlap_decisions(decisions: List[OverlapDecision]) -> str:
    """One line per overlap decision."""
    lines = ["Overlap decisions:"]
    for d in decisions:
        if d.action == "merged":
            lines.append(f"  merged   {d.other} into {d.kept} ({d.ratio:.0%} overlap): {d.detail}")
        else:
            lines.append(f"  removed  {d.other} ({d.ratio:.0%} overlap with {d.kept}): {d.detail}")
    return "\n".join(lines)