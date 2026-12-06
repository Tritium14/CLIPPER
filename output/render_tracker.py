"""Records each clip's progress in the CSV database while it is rendered.

The tracker is called by the batch code: started() before a clip renders,
succeeded() or failed() after. A database problem (for example the CSV is open
in Excel) is logged as a warning and never stops the video rendering.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

from analysis.clip_scorer import ScoredClip
from config import AppConfig
from output.clip_record_builder import build_record, clip_id_for
from output.csv_manager import (
    STATUS_EXPORTED,
    STATUS_FAILED,
    STATUS_PROCESSING,
    ClipDatabase,
    csv_path_for,
)
from output.output_errors import CsvDatabaseError

logger = logging.getLogger(__name__)


class RenderTracker:
    """Writes processing / exported / failed rows for one batch of clips."""

    def __init__(
        self,
        config: AppConfig,
        source_folder: str,
        source_name: str,
        source_url: str,
        render_type: str,
        database: Optional[ClipDatabase] = None,
    ) -> None:
        self.database = database or ClipDatabase(csv_path_for(config.paths.output_dir_path))
        self.source_folder = source_folder
        self.source_name = source_name
        self.source_url = source_url
        self.render_type = render_type
        self.write_failures = 0

    @property
    def path(self) -> Path:
        return self.database.path

    def lookup(self, item: ScoredClip) -> Optional[Dict[str, str]]:
        """This clip's existing database row (from an earlier run), or None."""
        clip = item.clip
        try:
            return self.database.get(clip_id_for(self.source_folder, self.render_type, clip.start, clip.end))
        except CsvDatabaseError as exc:
            logger.warning("Could not look up the clip database: %s", exc)
            return None

    def started(self, item: ScoredClip, output_path: Path) -> None:
        """Mark the clip as processing (written before any rendering begins)."""
        self._write(item, output_path, STATUS_PROCESSING)

    def succeeded(self, item: ScoredClip, output_path: Path, actual_duration: Optional[float] = None) -> None:
        """Mark the clip as exported, with the measured length of the output file."""
        self._write(item, output_path, STATUS_EXPORTED, actual_duration=actual_duration)

    def failed(self, item: ScoredClip, output_path: Path, message: str) -> None:
        """Mark the clip as failed and keep the error text."""
        self._write(item, output_path, STATUS_FAILED, error_message=message)

    def _write(
        self,
        item: ScoredClip,
        output_path: Path,
        status: str,
        error_message: str = "",
        actual_duration: Optional[float] = None,
    ) -> None:
        record = build_record(
            item, self.source_folder, self.source_name, self.source_url, self.render_type,
            output_path, status=status, error_message=error_message, actual_duration=actual_duration,
        )
        try:
            self.database.upsert(record)
        except CsvDatabaseError as exc:
            self.write_failures += 1
            logger.warning("Clip database not updated for %s: %s", record.clip_id, exc)
