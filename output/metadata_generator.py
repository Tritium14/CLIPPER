"""Optional title / description / hashtags for each exported clip (no AI needed).

Built only from what the pipeline already knows (the AI's clip title, category and
reason), so it is deterministic and costs no tokens. Written next to the clip as a
.txt file you can copy from when uploading.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

from analysis.clip_scorer import ScoredClip
from output.output_errors import FileExportError

MAX_TITLE_LENGTH = 100  # YouTube's title limit


def build_metadata(item: ScoredClip) -> Dict[str, object]:
    """Return {'title', 'description', 'hashtags'} for a selected clip."""
    candidate = item.clip.candidate
    title = " ".join(candidate.title.split())
    if len(title) > MAX_TITLE_LENGTH:
        title = title[: MAX_TITLE_LENGTH - 3].rstrip() + "..."
    hashtags: List[str] = ["#shorts"]
    category = re.sub(r"[^A-Za-z0-9]+", "", candidate.category or "")
    if category:
        hashtags.append("#" + category.lower())
    return {
        "title": title,
        "description": " ".join((candidate.reason or "").split()),
        "hashtags": hashtags,
    }


def write_metadata(path: Path, item: ScoredClip) -> Path:
    """Write the metadata text file. Raises FileExportError if it cannot be written."""
    data = build_metadata(item)
    text = f"Title: {data['title']}\n\nDescription:\n{data['description']}\n\n{' '.join(data['hashtags'])}\n"
    try:
        Path(path).write_text(text, encoding="utf-8")
    except OSError as exc:
        raise FileExportError(f"Could not write metadata file {path}: {exc}") from exc
    return Path(path)
