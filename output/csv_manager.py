"""Crash-safe CSV database of selected and exported clips (Stage 10).

One row per clip, identified by its clip_id. A row is written when a clip
starts rendering and updated when it finishes or fails, so after a crash the
file still shows what was finished, what was running, and what failed.

How writes work:
  * A new clip_id is appended to the file (open, write, flush, fsync, close).
  * An existing clip_id is updated by rewriting the file to a temporary file
    and swapping it in, so a crash never leaves a half-written database.
  * If the file has an older or different set of columns, it is upgraded
    on the next write; values in known columns are kept.

The file is written as UTF-8 with a byte-order mark so Excel opens it correctly.
This module knows nothing about video or AI; it only stores rows.
"""

from __future__ import annotations

import csv
import logging
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from analysis.clip_models import SCORE_COMPONENTS
from output.output_errors import CsvDatabaseError

logger = logging.getLogger(__name__)

DATABASE_FILENAME = "clips_database.csv"

STATUS_PROCESSING = "processing"
STATUS_EXPORTED = "exported"
STATUS_FAILED = "failed"

# Column order of the CSV file.
CSV_COLUMNS = (
    "clip_id",
    "source_folder",
    "source_name",
    "source_url",
    "render_type",
    "rank",
    "title",
    "original_start",
    "original_end",
    "final_start",
    "final_end",
    "duration",
    "actual_duration",
    "overall_score",
    *(f"score_{name}" for name in SCORE_COMPONENTS),
    "output_filename",
    "output_path",
    "export_status",
    "error_message",
    "created_at",
    "updated_at",
)

_MAX_ERROR_LENGTH = 500


def csv_path_for(output_dir: Path) -> Path:
    """Where the database lives: <output_dir>/clips_database.csv (next to the exported clips)."""
    return Path(output_dir) / DATABASE_FILENAME


def utc_now() -> str:
    """Current time as an ISO 8601 string in UTC, to the second."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _seconds(value: Optional[float]) -> str:
    return "" if value is None else f"{value:.2f}"


def clean_error(message: str) -> str:
    """One line, at most 500 characters, so an error never breaks the CSV layout."""
    flat = " ".join((message or "").split())
    if len(flat) > _MAX_ERROR_LENGTH:
        flat = flat[: _MAX_ERROR_LENGTH - 3] + "..."
    return flat


@dataclass
class ClipRecord:
    """Everything stored for one clip. to_row() turns it into a CSV row."""

    clip_id: str
    source_folder: str = ""
    source_name: str = ""
    source_url: str = ""
    render_type: str = ""  # "cut", "vertical" or "subtitled"
    rank: int = 0
    title: str = ""
    original_start: Optional[float] = None
    original_end: Optional[float] = None
    final_start: Optional[float] = None
    final_end: Optional[float] = None
    duration: Optional[float] = None  # planned length (final_end - final_start)
    actual_duration: Optional[float] = None  # measured on the exported file
    overall_score: Optional[float] = None
    scores: Dict[str, float] = field(default_factory=dict)
    output_filename: str = ""
    output_path: str = ""
    export_status: str = STATUS_PROCESSING
    error_message: str = ""
    created_at: str = ""
    updated_at: str = ""

    def to_row(self) -> Dict[str, str]:
        """The record as a {column: text} dictionary covering every CSV column."""
        row = {
            "clip_id": self.clip_id,
            "source_folder": self.source_folder,
            "source_name": self.source_name,
            "source_url": self.source_url,
            "render_type": self.render_type,
            "rank": str(self.rank),
            "title": self.title,
            "original_start": _seconds(self.original_start),
            "original_end": _seconds(self.original_end),
            "final_start": _seconds(self.final_start),
            "final_end": _seconds(self.final_end),
            "duration": _seconds(self.duration),
            "actual_duration": _seconds(self.actual_duration),
            "overall_score": _seconds(self.overall_score),
            "output_filename": self.output_filename,
            "output_path": self.output_path,
            "export_status": self.export_status,
            "error_message": clean_error(self.error_message),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        for name in SCORE_COMPONENTS:
            row[f"score_{name}"] = _seconds(self.scores.get(name))
        return row


def _normalize(row: Dict[str, str]) -> Dict[str, str]:
    """A row with exactly the CSV columns; missing values become empty text."""
    return {column: str(row.get(column) or "") for column in CSV_COLUMNS}


class ClipDatabase:
    """Reads and updates the clip CSV file. Safe to share between threads."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()

    # ----- reading -------------------------------------------------------

    def _read_file(self) -> "tuple[List[str], List[Dict[str, str]]]":
        """Return (header, rows). A missing or empty file gives ([], [])."""
        if not self.path.is_file():
            return [], []
        try:
            with open(self.path, "r", newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                header = list(reader.fieldnames or [])
                rows = [dict(row) for row in reader if (row.get("clip_id") or "").strip()]
        except (OSError, csv.Error, UnicodeDecodeError) as exc:
            raise CsvDatabaseError(f"Could not read the clip database {self.path}: {exc}") from exc
        return header, rows

    def read_rows(self) -> List[Dict[str, str]]:
        """All rows, in file order, each with every CSV column as text."""
        with self._lock:
            _, rows = self._read_file()
            return [_normalize(row) for row in rows]

    def get(self, clip_id: str) -> Optional[Dict[str, str]]:
        """The row for a clip ID, or None."""
        for row in self.read_rows():
            if row["clip_id"] == clip_id:
                return row
        return None

    # ----- writing -------------------------------------------------------

    def upsert(self, record: ClipRecord) -> None:
        """Add the clip's row, or replace it if its clip_id is already stored.

        created_at is kept from the first time the clip was written; updated_at
        is set to now.

        Raises:
            CsvDatabaseError: if the file cannot be written.
        """
        if not record.clip_id.strip():
            raise CsvDatabaseError("A clip record needs a clip_id.")
        now = utc_now()
        with self._lock:
            header, rows = self._read_file()
            normalized = [_normalize(row) for row in rows]
            index = next((i for i, row in enumerate(normalized) if row["clip_id"] == record.clip_id), None)

            new_row = record.to_row()
            new_row["updated_at"] = now
            new_row["created_at"] = normalized[index]["created_at"] if index is not None else ""
            new_row["created_at"] = new_row["created_at"] or record.created_at or now

            if index is None and header == list(CSV_COLUMNS):
                self._append_row(new_row)
                return
            if index is None:
                normalized.append(new_row)
            else:
                normalized[index] = new_row
            self._rewrite(normalized)

    def update_status(
        self,
        clip_id: str,
        status: str,
        error_message: str = "",
        actual_duration: Optional[float] = None,
    ) -> None:
        """Change only the status (and error / measured length) of an existing row.

        Raises:
            CsvDatabaseError: if the clip is not in the database or the file cannot be written.
        """
        with self._lock:
            _, rows = self._read_file()
            normalized = [_normalize(row) for row in rows]
            for row in normalized:
                if row["clip_id"] == clip_id:
                    row["export_status"] = status
                    row["error_message"] = clean_error(error_message)
                    if actual_duration is not None:
                        row["actual_duration"] = _seconds(actual_duration)
                    row["updated_at"] = utc_now()
                    self._rewrite(normalized)
                    return
        raise CsvDatabaseError(f"Clip '{clip_id}' is not in the clip database {self.path}.")

    def _append_row(self, row: Dict[str, str]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=CSV_COLUMNS).writerow(row)
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            raise self._write_error(exc) from exc

    def _rewrite(self, rows: List[Dict[str, str]]) -> None:
        """Write the whole file to a temporary file, then swap it in."""
        temp = self.path.with_name(self.path.name + ".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(temp, "w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, self.path)
        except OSError as exc:
            try:
                temp.unlink()
            except OSError:
                pass
            raise self._write_error(exc) from exc

    def _write_error(self, exc: OSError) -> CsvDatabaseError:
        return CsvDatabaseError(
            f"Could not write the clip database {self.path}: {exc}. "
            "If the file is open in Excel, close it and run the step again."
        )
