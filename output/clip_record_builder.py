"""Builds a clip database record from a selected clip. No file or video access."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from analysis.candidate_store import safe_name
from analysis.clip_scorer import ScoredClip
from output.csv_manager import STATUS_PROCESSING, ClipRecord


def clip_id_for(source_folder: str, render_type: str, start: float, end: float) -> str:
    """A stable ID such as 'dQw4w9WgXcQ_subtitled_00125-00310'.

    It uses the clip's final times (whole seconds, like the output file names),
    not its rank, so re-running a selection that moves the rank does not create
    a second row for the same clip. The render type is part of the ID because
    the same moment can be rendered as a cut, a vertical clip and a subtitled clip.
    """
    return f"{safe_name(source_folder)}_{safe_name(render_type)}_{int(start):05d}-{int(round(end)):05d}"


def build_record(
    item: ScoredClip,
    source_folder: str,
    source_name: str,
    source_url: str,
    render_type: str,
    output_path: Path,
    status: str = STATUS_PROCESSING,
    error_message: str = "",
    actual_duration: Optional[float] = None,
) -> ClipRecord:
    """The database record for one selected clip and one output file."""
    clip = item.clip
    return ClipRecord(
        clip_id=clip_id_for(source_folder, render_type, clip.start, clip.end),
        source_folder=source_folder,
        source_name=source_name,
        source_url=source_url,
        render_type=render_type,
        rank=item.rank,
        title=clip.title,
        original_start=clip.original_start,
        original_end=clip.original_end,
        final_start=clip.start,
        final_end=clip.end,
        duration=clip.duration,
        actual_duration=actual_duration,
        overall_score=item.score,
        scores=dict(item.components),
        output_filename=Path(output_path).name,
        output_path=str(output_path),
        export_status=status,
        error_message=error_message,
    )
