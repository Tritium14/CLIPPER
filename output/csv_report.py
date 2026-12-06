"""Plain-text summary of the clip database for the console."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List


def _short(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


def format_database_table(rows: List[Dict[str, str]]) -> str:
    """A table of clips (one line each) followed by a count per status."""
    if not rows:
        return "The clip database is empty."
    header = f"{'Status':<10} {'Type':<10} {'Rank':>4} {'Score':>6} {'Length':>7}  {'Clip ID':<34} Details"
    lines = [header, "-" * len(header)]
    for row in rows:
        length = row.get("actual_duration") or row.get("duration") or ""
        detail = row["error_message"] if row["export_status"] == "failed" else row["title"]
        lines.append(
            f"{row['export_status']:<10} {row['render_type']:<10} {row['rank']:>4} "
            f"{row['overall_score']:>6} {length:>7}  {_short(row['clip_id'], 34):<34} {_short(detail, 60)}"
        )
    counts = Counter(row["export_status"] for row in rows)
    lines.append("")
    lines.append("Total " + str(len(rows)) + ": " + ", ".join(f"{n} {status}" for status, n in sorted(counts.items())))
    return "\n".join(lines)
