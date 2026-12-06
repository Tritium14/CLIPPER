"""Moves finished clips into the output folder and tidies temporary files (Stage 11).

Rules:
  * Final clips go to <output_dir>/<source folder>/<rank>_<title>.mp4
  * An existing file is never overwritten unless overwrite is requested; the new
    clip gets a numbered name (..._2.mp4) instead.
  * The copy is written to a ".part" file, size-checked, then renamed, so a crash
    never leaves a half-copied clip under a final name.
  * Temporary files are deleted only after the copy has been verified.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from analysis.candidate_store import safe_name
from config import AppConfig
from output.csv_manager import STATUS_EXPORTED
from output.output_errors import FileExportError

logger = logging.getLogger(__name__)


def export_filename(rank: int, title: str, container: str = "mp4") -> str:
    """A Windows-safe name such as '01_Escaping_6_Stars.mp4'."""
    return f"{rank:02d}_{safe_name(title)[:60]}.{container}"


def export_dir(config: AppConfig, source_folder: str) -> Path:
    """<output_dir>/<source folder>, where one video's final clips live."""
    return config.paths.output_dir_path / safe_name(source_folder)


def unique_path(path: Path) -> Path:
    """The path itself if free, otherwise the first free 'name_2.ext', 'name_3.ext', ..."""
    if not path.exists():
        return path
    for number in range(2, 1000):
        candidate = path.with_name(f"{path.stem}_{number}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise FileExportError(f"Could not find a free file name next to {path}.")


def export_clip(rendered: Path, destination_dir: Path, filename: str, overwrite: bool = False) -> Path:
    """Copy a rendered clip into the output folder and return its final path.

    Raises:
        FileExportError: if the rendered file is missing or the copy fails or is incomplete.
    """
    rendered = Path(rendered)
    if not rendered.is_file():
        raise FileExportError(f"The rendered clip is missing, so it cannot be exported: {rendered}")
    destination = Path(destination_dir) / filename
    if destination.exists() and not overwrite:
        destination = unique_path(destination)
    partial = destination.with_name(destination.name + ".part")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(rendered, partial)
        if partial.stat().st_size != rendered.stat().st_size:
            raise OSError("copied file has a different size than the original")
        os.replace(partial, destination)
    except OSError as exc:
        try:
            partial.unlink()
        except OSError:
            pass
        raise FileExportError(
            f"Could not copy {rendered.name} to {destination}: {exc}. "
            "If the file is open in a video player, close it and run the step again."
        ) from exc
    return destination


def remove_temp_files(rendered: Path) -> List[Path]:
    """Delete a rendered clip and its .ass file, then the folder if it is now empty. Never raises."""
    removed: List[Path] = []
    for path in (Path(rendered), Path(rendered).with_suffix(".ass")):
        try:
            if path.is_file():
                path.unlink()
                removed.append(path)
        except OSError as exc:
            logger.warning("Could not delete temporary file %s: %s", path, exc)
    try:
        Path(rendered).parent.rmdir()  # only succeeds when the folder is empty
    except OSError:
        pass
    return removed


def is_already_exported(row: Optional[Dict[str, str]]) -> bool:
    """True if the database row says 'exported' and that file still exists on disk."""
    if not row or row.get("export_status") != STATUS_EXPORTED:
        return False
    path = row.get("output_path", "")
    return bool(path) and Path(path).is_file()
