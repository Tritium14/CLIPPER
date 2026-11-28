"""Formats refined and rejected clips as readable text."""

from __future__ import annotations

from typing import List

from input.timestamp_utils import format_timestamp
from optimization.refined_clip import RefinedClip, RejectedClip


def _span(start: float, end: float) -> str:
    return f"{format_timestamp(start)}-{format_timestamp(end)}"


def format_refined_table(clips: List[RefinedClip]) -> str:
    """Table of final clip times next to the AI's original times, with the changes made."""
    lines = [f"{'#':>3}  {'Final time':<17} {'Len':>5}  {'AI time':<17} Title"]
    for number, clip in enumerate(clips, start=1):
        title = clip.title if len(clip.title) <= 50 else clip.title[:47] + "..."
        lines.append(
            f"{number:>3}  {_span(clip.start, clip.end):<17} {clip.duration:>4.0f}s  "
            f"{_span(clip.original_start, clip.original_end):<17} {title}"
        )
        for note in clip.adjustments:
            lines.append(f"       - {note}")
    return "\n".join(lines)


def format_rejected(rejected: List[RejectedClip]) -> str:
    """List of rejected candidates with the reason for each."""
    lines = ["Rejected during boundary optimization:"]
    for item in rejected:
        candidate = item.candidate
        lines.append(f"  {_span(candidate.start, candidate.end)} {candidate.title}: {item.reason}")
    return "\n".join(lines)