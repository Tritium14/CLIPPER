"""Runs one FFmpeg command, optionally reporting encoding progress.

Progress comes from FFmpeg's own '-progress pipe:1' output, which prints the
position reached in the output once every half second. Reading it costs almost
nothing, so showing an ETA does not slow the encode.
"""

from __future__ import annotations

import logging
import subprocess
import threading
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)

PROGRESS_INTERVAL_SECONDS = 0.5
ProgressCallback = Callable[[float, float], None]  # (seconds encoded so far, total seconds)


def parse_progress_line(line: str) -> Optional[float]:
    """Seconds encoded so far from an 'out_time_us=' line, or None for any other line."""
    line = line.strip()
    if not line.startswith("out_time_us="):
        return None
    try:
        return max(int(line.split("=", 1)[1]), 0) / 1_000_000
    except ValueError:  # FFmpeg prints 'N/A' before the first frame
        return None


def _with_progress_options(command: List[str]) -> List[str]:
    """Insert the progress options before the output file (the last argument)."""
    return command[:-1] + [
        "-progress", "pipe:1",
        "-nostats",
        "-stats_period", str(PROGRESS_INTERVAL_SECONDS),
        command[-1],
    ]


def run_ffmpeg(
    command: List[str],
    timeout: float = 900,
    expected_duration: Optional[float] = None,
    on_progress: Optional[ProgressCallback] = None,
    **_ignored,
) -> "subprocess.CompletedProcess[str]":
    """Run an FFmpeg command (an argument list; the last argument must be the output file).

    Returns a CompletedProcess whose stderr holds FFmpeg's messages.

    Raises:
        subprocess.TimeoutExpired: if FFmpeg runs longer than timeout seconds (it is killed).
        FileNotFoundError / OSError: if FFmpeg cannot be started.
    """
    if on_progress is None:
        return subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace",
            check=False, timeout=timeout,
        )

    process = subprocess.Popen(
        _with_progress_options(command),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
    )
    stderr_parts: List[str] = []
    drain = threading.Thread(target=lambda: stderr_parts.append(process.stderr.read()), daemon=True)
    drain.start()

    timed_out = threading.Event()

    def _kill() -> None:
        timed_out.set()
        process.kill()

    watchdog = threading.Timer(timeout, _kill)
    watchdog.daemon = True
    watchdog.start()
    total = float(expected_duration or 0.0)
    callback: Optional[ProgressCallback] = on_progress
    try:
        for line in process.stdout:
            done = parse_progress_line(line)
            if done is not None and callback is not None:
                try:
                    callback(done, total)
                except Exception as exc:  # a display problem must never break the encode
                    logger.debug("Progress callback failed and was disabled: %s", exc)
                    callback = None
        process.wait()
    finally:
        watchdog.cancel()
        if process.poll() is None:  # e.g. Ctrl+C: do not leave FFmpeg running
            process.kill()
            process.wait()
        drain.join(timeout=5)

    if timed_out.is_set():
        raise subprocess.TimeoutExpired(command, timeout)
    return subprocess.CompletedProcess(command, process.returncode, "", "".join(stderr_parts))
