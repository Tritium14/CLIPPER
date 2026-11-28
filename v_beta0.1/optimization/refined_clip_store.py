"""Saves and loads refined clips as JSON."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from analysis.candidate_store import safe_name
from optimization.optimization_errors import RefinedClipStoreError
from optimization.refined_clip import RefinedClip

logger = logging.getLogger(__name__)


def refined_file_path(data_dir: Path, name: str) -> Path:
    """Where the refined clips for a source are stored: <data_dir>/candidates/<name>_refined.json."""
    return Path(data_dir) / "candidates" / f"{safe_name(name)}_refined.json"


def save_refined_clips(path: Path, clips: List[RefinedClip], source_name: str = "") -> None:
    """Write refined clips to a JSON file (written atomically).

    Raises:
        RefinedClipStoreError: if the file cannot be written.
    """
    path = Path(path)
    payload: Dict[str, Any] = {
        "source": source_name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "clips": [clip.to_dict() for clip in clips],
    }
    temp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        temp_path.replace(path)
    except OSError as exc:
        raise RefinedClipStoreError(f"Cannot write refined clips file '{path}': {exc}") from exc
    logger.info("Saved %d refined clip(s) to %s", len(clips), path)


def load_refined_clips(path: Path) -> Tuple[List[RefinedClip], Dict[str, Any]]:
    """Read refined clips from a JSON file. Returns (clips, metadata).

    Raises:
        RefinedClipStoreError: if the file is missing, unreadable, or malformed.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RefinedClipStoreError(f"Refined clips file not found: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise RefinedClipStoreError(f"Cannot read refined clips file '{path}': {exc}") from exc

    try:
        clips = [RefinedClip.from_dict(item) for item in data["clips"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise RefinedClipStoreError(f"Refined clips file '{path}' is malformed: {exc}") from exc
    return clips, {"source": data.get("source", ""), "created": data.get("created", "")}