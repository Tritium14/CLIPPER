"""Terminal progress line with percentage, elapsed time, speed, and ETA for one render."""

from __future__ import annotations

import sys
import time
from typing import Callable, Optional, TextIO

BAR_WIDTH = 20
MIN_SECONDS_BEFORE_ETA = 1.0


def format_clock(seconds: float) -> str:
    """'m:ss', or 'h:mm:ss' for an hour or more."""
    total = max(int(round(seconds)), 0)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


class RenderProgress:
    """Callable progress reporter: pass an instance as the progress callback, then call finish().

    In a terminal it redraws one line (at most every min_interval seconds). When the
    output is redirected to a file or pipe it prints a plain line every step_percent
    instead, so logs are not filled with carriage returns.
    """

    def __init__(
        self,
        label: str,
        stream: Optional[TextIO] = None,
        clock: Callable[[], float] = time.monotonic,
        min_interval: float = 0.5,
        step_percent: int = 25,
    ) -> None:
        self.label = label
        self._stream = stream
        self._clock = clock
        self._min_interval = min_interval
        self._step = max(step_percent, 1)
        self._started = clock()
        self._last_draw = -1e9
        self._next_step = self._step
        self._inline = False
        self._last_length = 0

    @property
    def stream(self) -> TextIO:
        return self._stream if self._stream is not None else sys.stdout

    def _is_terminal(self) -> bool:
        isatty = getattr(self.stream, "isatty", None)
        return bool(isatty and isatty())

    def _line(self, done: float, total: float) -> str:
        fraction = min(max(done / total, 0.0), 1.0)
        elapsed = self._clock() - self._started
        filled = int(round(fraction * BAR_WIDTH))
        bar = "#" * filled + "-" * (BAR_WIDTH - filled)
        if done > 0 and elapsed >= MIN_SECONDS_BEFORE_ETA:
            speed = done / elapsed
            eta = format_clock((total - done) / speed)
            speed_text = f"{speed:.1f}x"
        else:
            eta, speed_text = "--:--", "--"
        return (
            f"  {self.label} [{bar}] {fraction * 100:3.0f}%  "
            f"elapsed {format_clock(elapsed)}  ETA {eta}  {speed_text}"
        )

    def __call__(self, done: float, total: float) -> None:
        if total <= 0:
            return
        now = self._clock()
        fraction = min(max(done / total, 0.0), 1.0)
        if self._is_terminal():
            if now - self._last_draw < self._min_interval and fraction < 1.0:
                return
            self._last_draw = now
            text = self._line(done, total)
            self.stream.write("\r" + text.ljust(self._last_length))
            self.stream.flush()
            self._last_length = len(text)
            self._inline = True
        elif fraction * 100 >= self._next_step:
            self.stream.write(self._line(done, total) + "\n")
            self.stream.flush()
            while self._next_step <= fraction * 100:
                self._next_step += self._step

    def finish(self, success: bool = True) -> None:
        """Replace the progress line with a final 'done' or 'failed' line."""
        elapsed = format_clock(self._clock() - self._started)
        text = f"  {self.label} {'done' if success else 'FAILED'} in {elapsed}"
        if self._inline:
            self.stream.write("\r" + text.ljust(self._last_length) + "\n")
        else:
            self.stream.write(text + "\n")
        self.stream.flush()
        self._inline = False
