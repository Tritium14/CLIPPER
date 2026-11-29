"""Refines AI clip candidates into final clip boundaries.

The AI picks the moment; Python decides the exact cut points. For every candidate:

1. The start is moved back (or slightly forward) to the beginning of a sentence.
2. The end is moved forward (or back) to the end of a sentence, so the payoff of
   a story is not cut off.
3. Leading and trailing filler such as "um, yeah." is removed.
4. Clips shorter than the minimum are extended by whole sentences.
5. Clips longer than the preferred maximum are shortened at sentence boundaries
   (keeping the opening, or failing that the ending). A clip that cannot reach
   the preferred maximum is kept only if it fits the absolute maximum; otherwise
   it is rejected. A shortened clip must keep a minimum fraction of its content.
6. Small padding is added around the speech and the final duration is validated.

Sentence boundaries come from terminal punctuation in the transcript. If the
transcript has no punctuation, pauses between captions are used. If it has
neither, clips are cut at caption edges and a warning is reported.

Limitation: boundaries are chosen at caption-segment granularity, so a cut can
only fall between captions, not inside one.
"""

from __future__ import annotations

import logging
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from analysis.clip_models import ClipCandidate
from config import AppConfig, BoundaryConfig
from input.transcript_models import Transcript, TranscriptSegment
from optimization.duration_validator import check_duration
from optimization.refined_clip import RefinedClip, RejectedClip

logger = logging.getLogger(__name__)

_TERMINAL_RE = re.compile(r"[.!?…][\"'”’)\]]*\s*$")
_WORD_RE = re.compile(r"[a-z']+")
_FILLER_WORDS = frozenset(
    {
        "um", "uh", "uhm", "hmm", "mm", "mhm", "ah", "oh", "so", "yeah", "yep",
        "okay", "ok", "well", "right", "alright", "like", "and", "but", "anyway", "anyways",
    }
)
MIN_PUNCTUATION_RATIO = 0.2
MAX_FILLER_TRIM = 3
# The end trim never cuts the last caption shorter than this.
MIN_LAST_SEGMENT_SECONDS = 0.5


class _Reject(Exception):
    """Internal: this candidate cannot become a valid clip."""


@dataclass
class BoundaryResult:
    """Outcome of boundary optimization."""

    clips: List[RefinedClip]
    rejected: List[RejectedClip]
    warnings: List[str] = field(default_factory=list)


class SentenceTimeline:
    """Knows where natural boundaries lie between transcript segments.

    Boundary i is the point between segment i-1 and segment i (0 is the start of
    the transcript and count is the end).
    """

    def __init__(self, segments: List[TranscriptSegment], pause_threshold_seconds: float) -> None:
        self.segments = segments
        self.count = len(segments)
        self.starts = [s.start for s in segments]

        terminal = [bool(_TERMINAL_RE.search(s.text)) for s in segments]
        ratio = sum(terminal) / self.count if self.count else 0.0
        self.punctuated = ratio >= MIN_PUNCTUATION_RATIO

        natural = [True] * (self.count + 1)
        interior_found = False
        for i in range(1, self.count):
            if self.punctuated:
                is_natural = terminal[i - 1]
            else:
                gap = segments[i].start - segments[i - 1].effective_end
                is_natural = gap >= pause_threshold_seconds
            natural[i] = is_natural
            interior_found = interior_found or is_natural

        # With no sentence information at all, every caption edge is accepted.
        self.fallback_to_caption_edges = self.count > 1 and not interior_found
        if self.fallback_to_caption_edges:
            natural = [True] * (self.count + 1)
        self._natural = natural

    def is_natural(self, boundary: int) -> bool:
        return self._natural[boundary]

    def start_index(self, seconds: float) -> int:
        """Index of the segment a clip starting at this time begins in."""
        i = bisect_right(self.starts, seconds) - 1
        if i < 0:
            return 0
        if seconds >= self.segments[i].effective_end and i + 1 < self.count:
            return i + 1
        return i

    def end_index(self, seconds: float) -> int:
        """Index of the last segment that starts before this time."""
        return max(bisect_left(self.starts, seconds) - 1, 0)

    def length(self, first: int, last: int) -> float:
        """Seconds from the start of segment first to the end of segment last."""
        return self.segments[last].effective_end - self.segments[first].start


def _is_filler(segment: TranscriptSegment) -> bool:
    words = _WORD_RE.findall(segment.text.lower())
    return 0 < len(words) <= 3 and all(word in _FILLER_WORDS for word in words)


def _snap_start(tl: SentenceTimeline, i0: int, cfg: BoundaryConfig) -> int:
    """Move the start to a sentence start: back first, then slightly forward."""
    if tl.is_natural(i0):
        return i0
    anchor = tl.segments[i0].start
    i = i0 - 1
    while i >= 0 and anchor - tl.segments[i].start <= cfg.max_backtrack_seconds:
        if tl.is_natural(i):
            return i
        i -= 1
    i = i0 + 1
    while i < tl.count and tl.segments[i].start - anchor <= cfg.max_forward_start_seconds:
        if tl.is_natural(i):
            return i
        i += 1
    return i0


def _snap_end(tl: SentenceTimeline, j0: int, first: int, cfg: BoundaryConfig) -> int:
    """Move the end to a sentence end: forward first (keeps the payoff), then back."""
    if tl.is_natural(j0 + 1):
        return j0
    anchor = tl.segments[j0].effective_end
    j = j0 + 1
    while j < tl.count and tl.segments[j].effective_end - anchor <= cfg.max_extend_seconds:
        if tl.is_natural(j + 1):
            return j
        j += 1
    j = j0 - 1
    while j >= first and anchor - tl.segments[j].effective_end <= cfg.max_backtrack_seconds:
        if tl.is_natural(j + 1):
            return j
        j -= 1
    return j0


def _trim_filler(
    tl: SentenceTimeline, first: int, last: int, min_length: float
) -> Tuple[int, int, int, int]:
    """Drop filler-only segments at either edge. Returns (first, last, start_removed, end_removed)."""
    removed_start = 0
    removed_end = 0
    while (
        removed_start < MAX_FILLER_TRIM
        and first < last
        and _is_filler(tl.segments[first])
        and tl.is_natural(first + 1)
        and tl.length(first + 1, last) >= min_length
    ):
        first += 1
        removed_start += 1
    while (
        removed_end < MAX_FILLER_TRIM
        and last > first
        and _is_filler(tl.segments[last])
        and tl.is_natural(last)
        and tl.length(first, last - 1) >= min_length
    ):
        last -= 1
        removed_end += 1
    return first, last, removed_start, removed_end


def _extend_to_minimum(
    tl: SentenceTimeline, first: int, last: int, min_length: float, cfg: BoundaryConfig
) -> Tuple[int, int]:
    """Add whole sentences (after the end first, then before the start) until long enough."""
    anchor_end = tl.segments[last].effective_end
    while tl.length(first, last) < min_length:
        found: Optional[int] = None
        for k in range(last + 1, tl.count):
            if tl.segments[k].effective_end - anchor_end > cfg.max_extend_seconds:
                break
            if tl.is_natural(k + 1):
                found = k
                break
        if found is None:
            break
        last = found

    anchor_start = tl.segments[first].start
    while tl.length(first, last) < min_length:
        found = None
        for k in range(first - 1, -1, -1):
            if anchor_start - tl.segments[k].start > cfg.max_backtrack_seconds:
                break
            if tl.is_natural(k):
                found = k
                break
        if found is None:
            break
        first = found
    return first, last


def _shorten(
    tl: SentenceTimeline,
    first: int,
    last: int,
    limit: float,
    base_length: float,
    min_length: float,
    cfg: BoundaryConfig,
) -> Optional[Tuple[int, int]]:
    """Shorten to at most limit seconds at sentence boundaries, or return None.

    Keeps the opening (hook and setup) if possible, otherwise keeps the ending.
    The result must keep at least min_retained_fraction of base_length and at
    least min_length seconds.
    """
    required = max(min_length, cfg.min_retained_fraction * base_length)
    for k in range(last - 1, first - 1, -1):
        length = tl.length(first, k)
        if length < required:
            break
        if length <= limit and tl.is_natural(k + 1):
            return first, k
    for k in range(first + 1, last + 1):
        length = tl.length(k, last)
        if length < required:
            break
        if length <= limit and tl.is_natural(k):
            return k, last
    return None


def _refine_candidate(candidate: ClipCandidate, tl: SentenceTimeline, config: AppConfig) -> RefinedClip:
    if tl.count == 0:
        raise _Reject("The transcript has no text.")
    segments = tl.segments
    if candidate.end <= segments[0].start or candidate.start >= segments[-1].effective_end:
        raise _Reject("The clip lies outside the transcript.")

    cfg = config.boundaries
    limits = config.durations
    pad_total = cfg.lead_in_padding_seconds + cfg.tail_padding_seconds
    limit_preferred = limits.preferred_max_seconds - pad_total
    limit_absolute = limits.absolute_max_seconds - pad_total
    notes: List[str] = []

    first = _snap_start(tl, tl.start_index(candidate.start), cfg)
    last = max(tl.end_index(candidate.end), first)
    last = _snap_end(tl, last, first, cfg)

    if cfg.trim_filler:
        first, last, removed_start, removed_end = _trim_filler(tl, first, last, limits.min_seconds)
        if removed_start:
            notes.append(f"removed {removed_start} filler segment(s) at the start")
        if removed_end:
            notes.append(f"removed {removed_end} filler segment(s) at the end")

    if tl.length(first, last) < limits.min_seconds:
        first, last = _extend_to_minimum(tl, first, last, limits.min_seconds, cfg)
        length = tl.length(first, last)
        if length < limits.min_seconds:
            raise _Reject(
                f"Only {length:.0f}s of transcript is available around this moment, "
                f"less than the {limits.min_seconds:.0f}s minimum."
            )
        notes.append("extended with neighbouring sentences to reach the minimum length")

    length = tl.length(first, last)
    if length > limit_preferred:
        shortened = _shorten(tl, first, last, limit_preferred, length, limits.min_seconds, cfg)
        if shortened is None and length > limit_absolute:
            shortened = _shorten(tl, first, last, limit_absolute, length, limits.min_seconds, cfg)
            if shortened is None:
                raise _Reject(
                    f"Cannot be shortened to the {limits.absolute_max_seconds:.0f}s maximum at "
                    f"sentence boundaries without losing too much of the clip."
                )
            notes.append("could not reach the preferred length; trimmed to fit the absolute maximum")
        elif shortened is None:
            notes.append(
                f"kept at {length:.0f}s: longer than the preferred "
                f"{limits.preferred_max_seconds:.0f}s but within the absolute maximum"
            )
        if shortened is not None:
            first, last = shortened
            notes.append(
                f"shortened from {length:.0f}s to {tl.length(first, last):.0f}s to fit the length limit"
            )

    seg_first, seg_last = segments[first], segments[last]
    previous_end = segments[first - 1].effective_end if first > 0 else 0.0
    start = max(seg_first.start - cfg.lead_in_padding_seconds, min(previous_end, seg_first.start), 0.0)
    end = seg_last.effective_end + cfg.tail_padding_seconds
    if last + 1 < tl.count:
        # Never run into the next caption. Auto-captions overlap: the last caption is still on
        # screen for a second or two after the next one has started, so its end time is too late.
        end = min(end, max(segments[last + 1].start, seg_last.start + MIN_LAST_SEGMENT_SECONDS))
    # Caption end times usually run later than the speech, so the next words can leak into
    # the clip. Finish a little early, but keep the last caption partly in and the minimum length.
    if cfg.end_trim_seconds > 0:
        floor = max(seg_last.start + MIN_LAST_SEGMENT_SECONDS, start + limits.min_seconds)
        end = max(end - cfg.end_trim_seconds, min(floor, end))
    start = round(start, 3)
    end = round(end, 3)

    check = check_duration(start, end, limits)
    if not check.is_exportable:
        raise _Reject(f"The final duration {check.describe()} is not allowed.")

    movement: List[str] = []
    for label, original, final in (("start", candidate.start, start), ("end", candidate.end, end)):
        delta = final - original
        if abs(delta) >= 0.5:
            movement.append(f"{label} moved {abs(delta):.1f}s {'earlier' if delta < 0 else 'later'}")

    start_ok = tl.is_natural(first)
    end_ok = tl.is_natural(last + 1)
    if not tl.fallback_to_caption_edges:
        if not start_ok:
            notes.append("start could not be aligned to a sentence boundary")
        if not end_ok:
            notes.append("end could not be aligned to a sentence boundary")

    return RefinedClip(
        candidate=candidate,
        start=start,
        end=end,
        adjustments=tuple(movement + notes),
        start_on_boundary=start_ok,
        end_on_boundary=end_ok,
    )


def optimize_boundaries(
    candidates: List[ClipCandidate], transcript: Transcript, config: AppConfig
) -> BoundaryResult:
    """Turn AI candidates into final clips with validated boundaries and durations.

    Candidates that cannot be fixed are returned in result.rejected with a reason.
    The kept clips are sorted by start time.
    """
    timeline = SentenceTimeline(transcript.segments, config.boundaries.pause_threshold_seconds)
    warnings: List[str] = []
    if timeline.fallback_to_caption_edges:
        warnings.append(
            "The transcript has no sentence punctuation or pauses, so clips are cut at "
            "caption edges and may start or end mid-sentence."
        )

    clips: List[RefinedClip] = []
    rejected: List[RejectedClip] = []
    for candidate in candidates:
        try:
            clips.append(_refine_candidate(candidate, timeline, config))
        except _Reject as exc:
            rejected.append(RejectedClip(candidate, str(exc)))
            logger.info("Rejected '%s' (%.0f-%.0fs): %s", candidate.title, candidate.start, candidate.end, exc)

    clips.sort(key=lambda clip: clip.start)
    logger.info("Boundary optimization kept %d clip(s) and rejected %d.", len(clips), len(rejected))
    return BoundaryResult(clips=clips, rejected=rejected, warnings=warnings)