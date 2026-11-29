"""Decides the name of the folder that belongs to one source video.

Every video gets its own folder, and the same name is used under every working
directory (``data/<kind>/<folder>/`` and ``temp/<kind>/<folder>/``):

* A video from YouTube is named by its YouTube video ID, e.g. ``dQw4w9WgXcQ``.
* Any other video (a local file, or a site without a YouTube ID) gets the next free
  number: ``1``, ``2``, ``3``, ...

Numbers are remembered in ``<data_dir>/source_registry.json`` so the same video always
lands in the same folder, even if the file is moved or the program is restarted. A local
file is recognised by its file name and size, so two different videos never share a
folder.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Set

from input.input_errors import VideoInputError

logger = logging.getLogger(__name__)

REGISTRY_FILE = "source_registry.json"
YOUTUBE_PLATFORM = "youtube"
_YOUTUBE_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


class SourceFolderError(VideoInputError):
    """The source-folder registry could not be read or written."""


def registry_path(data_dir: Path) -> Path:
    """Where the numbered-folder registry is kept."""
    return Path(data_dir) / REGISTRY_FILE


def local_file_key(path: Path, size_bytes: int) -> str:
    """Identity of a local video: its file name and size (not its location)."""
    return f"local:{Path(path).name.lower()}|{int(size_bytes)}"


def _load_registry(data_dir: Path) -> Dict[str, Any]:
    path = registry_path(data_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"videos": {}}
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Source registry '%s' is unreadable (%s); starting a new one.", path, exc)
        return {"videos": {}}
    videos = data.get("videos") if isinstance(data, dict) else None
    return {"videos": videos if isinstance(videos, dict) else {}}


def _save_registry(data_dir: Path, registry: Dict[str, Any]) -> None:
    path = registry_path(data_dir)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(temp_path, path)
    except OSError as exc:
        raise SourceFolderError(f"Cannot write the source registry '{path}': {exc}") from exc


def _numbers_on_disk(data_dir: Path) -> Set[int]:
    """Numbered video folders that already exist under data/<kind>/ (a safety net if the registry is lost)."""
    found: Set[int] = set()
    try:
        for kind_dir in Path(data_dir).iterdir():
            if not kind_dir.is_dir():
                continue
            for child in kind_dir.iterdir():
                if child.is_dir() and child.name.isdigit():
                    found.add(int(child.name))
    except OSError:
        pass
    return found


def numbered_folder(data_dir: Path, key: str, label: str = "") -> str:
    """The numeric folder for ``key``, assigning the next free number the first time it is seen.

    Raises:
        SourceFolderError: if a new number cannot be recorded.
    """
    data_dir = Path(data_dir)
    registry = _load_registry(data_dir)
    videos: Dict[str, Any] = registry["videos"]

    entry = videos.get(key)
    if isinstance(entry, dict) and str(entry.get("folder", "")).isdigit():
        return str(entry["folder"])

    used = _numbers_on_disk(data_dir)
    for item in videos.values():
        if isinstance(item, dict) and str(item.get("folder", "")).isdigit():
            used.add(int(item["folder"]))
    number = max(used, default=0) + 1

    videos[key] = {
        "folder": str(number),
        "name": label,
        "registered": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _save_registry(data_dir, registry)
    logger.info("Video '%s' assigned folder %d.", label or key, number)
    return str(number)


def remote_folder_name(data_dir: Path, platform: str, video_id: str, label: str = "") -> str:
    """Folder for a downloaded video: its YouTube ID, or a number for any other site."""
    if platform == YOUTUBE_PLATFORM and _YOUTUBE_ID.match(video_id or ""):
        return video_id
    return numbered_folder(data_dir, f"{platform}:{video_id}", label or f"{platform} {video_id}")


def local_folder_name(data_dir: Path, path: Path, size_bytes: int = 0) -> str:
    """Folder for a local file: the next free number, remembered by file name and size."""
    return numbered_folder(data_dir, local_file_key(path, size_bytes), Path(path).name)
