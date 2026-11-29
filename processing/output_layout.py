"""Where files are written: one folder per source video, under both data/ and temp/.

Layout:  <root>/<kind>/<source folder>/<files>

    data/source_videos/dQw4w9WgXcQ/youtube_dQw4w9WgXcQ.mp4
    data/candidates/dQw4w9WgXcQ/candidates.json  (+ refined.json, selected.json)
    temp/cuts/dQw4w9WgXcQ/rank01_0125-0310.mp4
    temp/vertical/dQw4w9WgXcQ/rank01_0125-0310.mp4
    temp/subtitled/dQw4w9WgXcQ/rank01_0125-0310.mp4   (its .ass file sits right beside it)
    temp/subtitled/1/rank02_0410-0555.mp4              (a local video: folder "1", "2", ...)

The source folder is the YouTube video ID for a YouTube video and the next free number
otherwise; input/source_folders.py decides the name and remembers the numbers.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import List

from analysis.candidate_store import safe_name
from config import AppConfig

logger = logging.getLogger(__name__)

# Old flat file names -> names inside the per-video folder (kept for videos processed before the change).
_LEGACY_DATA_FILES = {
    "_candidates.json": "candidates.json",
    "_refined.json": "refined.json",
    "_selected.json": "selected.json",
}


def render_dir(config: AppConfig, kind: str, source_folder: str) -> Path:
    """<temp_dir>/<kind>/<source_folder>, for kind such as 'cuts', 'vertical' or 'subtitled'."""
    return config.paths.temp_dir_path / kind / source_folder


def data_dir_for(config: AppConfig, kind: str, source_folder: str) -> Path:
    """<data_dir>/<kind>/<source_folder>, for kind such as 'source_videos' or 'candidates'."""
    return config.paths.data_dir_path / kind / source_folder


def migrate_legacy_data(config: AppConfig, legacy_stem: str, source_folder: str) -> List[Path]:
    """Move a video's old flat JSON files (data/candidates/<stem>_*.json) into its own folder.

    Only moves a file when the new location does not exist yet. Returns the new paths.
    """
    moved: List[Path] = []
    old_dir = config.paths.data_dir_path / "candidates"
    new_dir = data_dir_for(config, "candidates", source_folder)
    for suffix, new_name in _LEGACY_DATA_FILES.items():
        old = old_dir / f"{safe_name(legacy_stem)}{suffix}"
        new = new_dir / new_name
        if not old.is_file() or new.exists():
            continue
        try:
            new_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old), str(new))
        except OSError as exc:
            logger.warning("Could not move %s to %s: %s", old, new, exc)
            continue
        logger.info("Moved %s to %s", old, new)
        moved.append(new)
    return moved
