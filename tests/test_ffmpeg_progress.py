"""Tests for processing/ffmpeg_runner.py and processing/progress_display.py."""

import io
import subprocess
import sys

import pytest

from processing.ffmpeg_runner import parse_progress_line, run_ffmpeg
from processing.progress_display import RenderProgress, format_clock


# --- parsing ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "line,expected",
    [("out_time_us=2500000\n", 2.5), ("out_time_us=0", 0.0), ("out_time_us=-5", 0.0),
     ("out_time_us=N/A", None), ("frame=10", None), ("progress=continue", None), ("", None)],
)
def test_parse_progress_line(line, expected):
    assert parse_progress_line(line) == expected


# --- runner -----------------------------------------------------------------------------


def test_progress_callback_errors_do_not_break_the_run():
    script = "import sys\nprint('out_time_us=1000000', flush=True)\nprint('out_time_us=2000000', flush=True)\n"
    calls = []

    def bad(done, total):
        calls.append(done)
        raise RuntimeError("display bug")

    result = run_ffmpeg([sys.executable, "-c", script, "output.mp4"], timeout=20, expected_duration=2, on_progress=bad)
    assert result.returncode == 0
    assert calls == [1.0]  # disabled after the first failure


def test_progress_values_are_passed_with_total_and_stderr_is_captured():
    script = (
        "import sys\n"
        "print('out_time_us=1000000', flush=True)\n"
        "print('boom on stderr', file=sys.stderr)\n"
        "print('out_time_us=3000000', flush=True)\n"
        "sys.exit(3)\n"
    )
    calls = []
    result = run_ffmpeg(
        [sys.executable, "-c", script, "output.mp4"], timeout=20, expected_duration=4,
        on_progress=lambda d, t: calls.append((d, t)),
    )
    assert calls == [(1.0, 4.0), (3.0, 4.0)]
    assert result.returncode == 3
    assert "boom on stderr" in result.stderr


def test_timeout_kills_the_process_and_raises():
    with pytest.raises(subprocess.TimeoutExpired):
        run_ffmpeg(
            [sys.executable, "-c", "import time; time.sleep(30)", "output.mp4"],
            timeout=0.5, expected_duration=1, on_progress=lambda d, t: None,
        )


def test_without_progress_callback_it_still_runs_and_captures():
    result = run_ffmpeg([sys.executable, "-c", "import sys; print('x', file=sys.stderr)", "o"], timeout=20)
    assert result.returncode == 0 and "x" in result.stderr


# --- display ----------------------------------------------------------------------------


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class FakeStream(io.StringIO):
    def __init__(self, tty):
        super().__init__()
        self._tty = tty

    def isatty(self):
        return self._tty


@pytest.mark.parametrize("seconds,text", [(0, "0:00"), (59.6, "1:00"), (75, "1:15"), (3725, "1:02:05"), (-3, "0:00")])
def test_format_clock(seconds, text):
    assert format_clock(seconds) == text


def test_eta_is_calculated_from_speed():
    clock, stream = FakeClock(), FakeStream(tty=True)
    bar = RenderProgress("rank 1", stream=stream, clock=clock, min_interval=0)
    clock.now += 10  # 10 s elapsed, 20 of 60 media seconds done -> 2x speed -> 20 s left
    bar(20, 60)
    text = stream.getvalue()
    assert "33%" in text and "elapsed 0:10" in text and "ETA 0:20" in text and "2.0x" in text
    assert text.startswith("\r")


def test_eta_unknown_at_the_very_start():
    clock, stream = FakeClock(), FakeStream(tty=True)
    bar = RenderProgress("rank 1", stream=stream, clock=clock, min_interval=0)
    bar(0, 60)
    assert "ETA --:--" in stream.getvalue()


def test_terminal_redraws_are_rate_limited():
    clock, stream = FakeClock(), FakeStream(tty=True)
    bar = RenderProgress("r", stream=stream, clock=clock, min_interval=0.5)
    for step in range(10):
        bar(step, 100)  # clock does not advance
    assert stream.getvalue().count("\r") == 1


def test_redirected_output_gets_plain_lines_every_quarter():
    clock, stream = FakeClock(), FakeStream(tty=False)
    bar = RenderProgress("r", stream=stream, clock=clock)
    for done in range(0, 101, 5):
        clock.now += 1
        bar(done, 100)
    lines = stream.getvalue().splitlines()
    assert len(lines) == 4 and "\r" not in stream.getvalue()
    assert "25%" in lines[0] and "100%" in lines[-1]


def test_finish_reports_success_and_failure():
    clock, stream = FakeClock(), FakeStream(tty=True)
    bar = RenderProgress("rank 2", stream=stream, clock=clock, min_interval=0)
    bar(30, 60)
    clock.now += 75
    bar.finish(True)
    assert "rank 2 done in 1:15" in stream.getvalue() and stream.getvalue().endswith("\n")

    stream2 = FakeStream(tty=False)
    RenderProgress("rank 3", stream=stream2, clock=clock).finish(False)
    assert "FAILED" in stream2.getvalue()


def test_zero_total_is_ignored():
    stream = FakeStream(tty=True)
    RenderProgress("r", stream=stream)(5, 0)
    assert stream.getvalue() == ""
