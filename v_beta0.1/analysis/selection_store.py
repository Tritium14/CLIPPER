"""Saves and loads the final selected clips as JSON."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from analysis.analysis_errors import CandidateStoreError
from analysis.candidate_store import safe_name
from analysis.clip_scorer import ScoredClip

logger = logging.getLogger(__name__)


def selection_file_path(data_dir: Path, name: str) -> Path:
    """<data_dir>/candidates/<name>_selected.json"""
    return Path(data_dir) / "candidates" / f"{safe_name(name)}_selected.json"


def save_selection(path: Path, selected: List[ScoredClip], source_name: str = "") -> None:
    """Write the selected clips (atomically). Raises CandidateStoreError on failure."""
    path = Path(path)
    payload: Dict[str, Any] = {
        "source": source_name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected": [item.to_dict() for item in selected],
    }
    temp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        temp_path.replace(path)
    except OSError as exc:
        raise CandidateStoreError(f"Cannot write selection file '{path}': {exc}") from exc
    logger.info("Saved %d selected clip(s) to %s", len(selected), path)


def load_selection(path: Path) -> Tuple[List[ScoredClip], Dict[str, Any]]:
    """Read selected clips. Raises CandidateStoreError if missing or malformed."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CandidateStoreError(f"Selection file not found: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise CandidateStoreError(f"Cannot read selection file '{path}': {exc}") from exc
    try:
        selected = [ScoredClip.from_dict(item) for item in data["selected"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise CandidateStoreError(f"Selection file '{path}' is malformed: {exc}") from exc
    return selected, {"source": data.get("source", ""), "created": data.get("created", "")}