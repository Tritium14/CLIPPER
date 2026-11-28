"""Tests for processing/video_cutter.py.

Most tests use a fake FFmpeg runner. The last group runs the real FFmpeg on a short
generated video and is skipped if ffmpeg/ffprobe are not installed.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from config import AppConfig
from input.video_probe import VideoInfo, probe_video
from optimization.optimization_errors import DurationError
from processing import video_cutter
from processing.processing_errors import (
    CutVerificationError,
    FFmpegNotFoundError,
    SourceVideoError,
    VideoCutError,
)
from processing.video_cutter import build_cut_command, cut_clip, cut_filename, verify_cut


def make_info(path, duration=300.0, audio="aac"):
    return VideoInfo(
        path=Path(path), duration_seconds=duration, width=1280, height=720, fps=30.0,
        video_codec="h264", audio_codec=audio, rotation=0, size_bytes=1000,
    )


class FakeRunner:
    """Pretends to be subprocess.run: records the command and writes the output file."""

    def __init__(self, returncode=0, stderr="", write_output=True):
        self.returncode = returncode
        self.stderr = stderr
        self.write_output = write_output
        self.commands = []
        self.kwargs = []

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        self.kwargs.append(kwargs)
        if self.write_output and self.returncode == 0:
            Path(command[-1]).write_bytes(b"fake video bytes")
        return subprocess.CompletedProcess(command, self.returncode, stdout="", stderr=self.stderr)


@pytest.fixture
def config():
    return AppConfig()


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source.mp4"
    path.write_bytes(b"x")
    return path


@pytest.fixture
def fake_ffmpeg(monkeypatch):
    monkeypatch.setattr(video_cutter, "find_ffmpeg", lambda: "ffmpeg")


# --- command construction -------------------------------------------------------------


def test_command_seeks_before_input_and_uses_duration(config):
    command = build_cut_command("ffmpeg", Path("in.mp4"), 12.5, 30.0, Path("out.mp4"), config)
    assert isinstance(command, list)
    assert command.index("-ss") < command.index("-i")
    assert command[command.index("-ss") + 1] == "12.500"
    assert command[command.index("-t") + 1] == "30.000"
    assert command.index("-i") < command.index("-t")
    assert command[-1] == "out.mp4"


def test_command_re_encodes_with_configured_settings(config):
    command = build_cut_command("ffmpeg", Path("in.mp4"), 0, 30, Path("out.mp4"), config)
    assert "copy" not in command
    assert command[command.index("-c:v") + 1] == config.export.video_codec
    assert command[command.index("-crf") + 1] == str(config.export.crf)
    assert command[command.index("-preset") + 1] == config.export.preset
    assert command[command.index("-c:a") + 1] == config.export.audio_codec
    assert command[command.index("-pix_fmt") + 1] == config.export.pixel_format
    assert "0:a:0?" in command


def test_command_without_audio_has_no_audio_options(config):
    command = build_cut_command("ffmpeg", Path("in.mp4"), 0, 30, Path("out.mp4"), config, include_audio=False)
    assert "-c:a" not in command
    assert "0:a:0?" not in command


def test_paths_with_spaces_stay_single_arguments(config):
    # str(Path(...)) uses the platform's separator ('\\' on Windows), so compare against that.
    source = Path("my video.mp4")
    output = Path("out dir") / "my clip.mp4"
    command = build_cut_command("ffmpeg", source, 0, 30, output, config)
    assert str(source) in command
    assert str(output) in command


# --- file names -----------------------------------------------------------------------


def test_cut_filename_is_safe_and_descriptive():
    assert cut_filename("My: Video?", 2, 125.4, 310.6) == "My_Video_rank02_0125-0311.mp4"


# --- success path ---------------------------------------------------------------------


def test_cut_success_returns_result_and_replaces_part_file(tmp_path, source, config, fake_ffmpeg, monkeypatch):
    out = tmp_path / "cuts" / "clip.mp4"
    monkeypatch.setattr(video_cutter, "probe_video", lambda path: make_info(path, duration=60.2))
    runner = FakeRunner()
    result = cut_clip(source, 100.0, 160.0, out, config, source_info=make_info(source), runner=runner)

    assert out.exists()
    assert not list(out.parent.glob("*.part.mp4"))
    assert result.path == out
    assert result.requested_duration == pytest.approx(60.0)
    assert result.actual_duration == pytest.approx(60.2)
    assert result.has_audio is True
    # Temp file is what FFmpeg writes to; shell is never used; a timeout is always set.
    assert runner.commands[0][-1].endswith(".part.mp4")
    assert runner.kwargs[0].get("shell") is None
    assert runner.kwargs[0]["timeout"] > 0


def test_source_without_audio_is_cut_without_audio_and_not_failed(tmp_path, source, config, fake_ffmpeg, monkeypatch):
    monkeypatch.setattr(video_cutter, "probe_video", lambda path: make_info(path, 60.0, audio=None))
    runner = FakeRunner()
    result = cut_clip(source, 0, 60, tmp_path / "o.mp4", config, source_info=make_info(source, audio=None), runner=runner)
    assert "-c:a" not in runner.commands[0]
    assert result.has_audio is False


def test_end_slightly_past_source_is_clamped(tmp_path, source, config, fake_ffmpeg, monkeypatch):
    monkeypatch.setattr(video_cutter, "probe_video", lambda path: make_info(path, 40.0))
    runner = FakeRunner()
    result = cut_clip(source, 0, 40.6, tmp_path / "o.mp4", config, source_info=make_info(source, 40.0), runner=runner)
    assert result.end == pytest.approx(40.0)


# --- safeguards before cutting --------------------------------------------------------


def test_missing_source_raises(tmp_path, config, fake_ffmpeg):
    runner = FakeRunner()
    with pytest.raises(SourceVideoError, match="not found"):
        cut_clip(tmp_path / "nope.mp4", 0, 60, tmp_path / "o.mp4", config, runner=runner)
    assert runner.commands == []


def test_directory_as_source_raises(tmp_path, config, fake_ffmpeg):
    with pytest.raises(SourceVideoError):
        cut_clip(tmp_path, 0, 60, tmp_path / "o.mp4", config, runner=FakeRunner())


@pytest.mark.parametrize("start,end", [(0, 200.5), (0, 250), (10, 400)])
def test_clip_over_absolute_maximum_is_refused_before_ffmpeg(tmp_path, source, config, fake_ffmpeg, start, end):
    runner = FakeRunner()
    with pytest.raises(DurationError):
        cut_clip(source, start, end, tmp_path / "o.mp4", config, runner=runner)
    assert runner.commands == []


def test_exactly_200_seconds_is_allowed(tmp_path, source, config, fake_ffmpeg, monkeypatch):
    monkeypatch.setattr(video_cutter, "probe_video", lambda path: make_info(path, 200.0))
    result = cut_clip(source, 0, 200, tmp_path / "o.mp4", config, source_info=make_info(source), runner=FakeRunner())
    assert result.requested_duration == pytest.approx(200.0)


def test_too_short_and_reversed_ranges_refused(tmp_path, source, config, fake_ffmpeg):
    runner = FakeRunner()
    with pytest.raises(DurationError):
        cut_clip(source, 10, 15, tmp_path / "o.mp4", config, runner=runner)
    with pytest.raises(DurationError):
        cut_clip(source, 60, 30, tmp_path / "o.mp4", config, runner=runner)
    assert runner.commands == []


def test_negative_start_refused(tmp_path, source, config, fake_ffmpeg):
    with pytest.raises(SourceVideoError):
        cut_clip(source, -1, 60, tmp_path / "o.mp4", config, runner=FakeRunner())


def test_range_outside_source_refused(tmp_path, source, config, fake_ffmpeg):
    info = make_info(source, duration=100.0)
    with pytest.raises(SourceVideoError, match="only"):
        cut_clip(source, 120, 180, tmp_path / "o.mp4", config, source_info=info, runner=FakeRunner())
    with pytest.raises(SourceVideoError, match="only"):
        cut_clip(source, 50, 150, tmp_path / "o.mp4", config, source_info=info, runner=FakeRunner())


def test_missing_ffmpeg_binary_raises(tmp_path, source, config, monkeypatch):
    monkeypatch.setattr(video_cutter.shutil, "which", lambda name: None)
    with pytest.raises(FFmpegNotFoundError, match="PATH"):
        cut_clip(source, 0, 60, tmp_path / "o.mp4", config, runner=FakeRunner())


def test_ffmpeg_vanishing_at_launch_raises(tmp_path, source, config, fake_ffmpeg):
    def runner(command, **kwargs):
        raise FileNotFoundError("ffmpeg")

    with pytest.raises(FFmpegNotFoundError):
        cut_clip(source, 0, 60, tmp_path / "o.mp4", config, runner=runner)


# --- FFmpeg failures ------------------------------------------------------------------


def test_ffmpeg_failure_logs_and_raises_with_stderr(tmp_path, source, config, fake_ffmpeg, caplog):
    out = tmp_path / "o.mp4"
    runner = FakeRunner(returncode=1, stderr="line one\nInvalid data found when processing input\n")
    with caplog.at_level("ERROR"):
        with pytest.raises(VideoCutError, match="Invalid data found"):
            cut_clip(source, 0, 60, out, config, runner=runner)
    assert "Invalid data found" in caplog.text
    assert not out.exists()


def test_failure_removes_partial_file(tmp_path, source, config, fake_ffmpeg):
    out = tmp_path / "o.mp4"

    def runner(command, **kwargs):
        Path(command[-1]).write_bytes(b"half written")
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="boom")

    with pytest.raises(VideoCutError):
        cut_clip(source, 0, 60, out, config, runner=runner)
    assert list(tmp_path.glob("*.part.mp4")) == []
    assert not out.exists()


def test_timeout_raises_clear_error(tmp_path, source, config, fake_ffmpeg):
    def runner(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 1)

    with pytest.raises(VideoCutError, match="did not finish"):
        cut_clip(source, 0, 60, tmp_path / "o.mp4", config, runner=runner)


def test_success_without_output_file_raises(tmp_path, source, config, fake_ffmpeg):
    with pytest.raises(VideoCutError, match="no output"):
        cut_clip(source, 0, 60, tmp_path / "o.mp4", config, runner=FakeRunner(write_output=False))


def test_failed_cut_keeps_existing_clip_untouched(tmp_path, source, config, fake_ffmpeg):
    out = tmp_path / "o.mp4"
    out.write_bytes(b"old good clip")
    with pytest.raises(VideoCutError):
        cut_clip(source, 0, 60, out, config, runner=FakeRunner(returncode=1, stderr="x"))
    assert out.read_bytes() == b"old good clip"


# --- verification ---------------------------------------------------------------------


def test_verify_rejects_wrong_length(tmp_path, monkeypatch):
    monkeypatch.setattr(video_cutter, "probe_video", lambda path: make_info(path, 45.0))
    with pytest.raises(CutVerificationError, match="differs"):
        verify_cut(tmp_path / "x.mp4", 60.0, expect_audio=True)


def test_verify_rejects_missing_audio(tmp_path, monkeypatch):
    monkeypatch.setattr(video_cutter, "probe_video", lambda path: make_info(path, 60.0, audio=None))
    with pytest.raises(CutVerificationError, match="no audio|none"):
        verify_cut(tmp_path / "x.mp4", 60.0, expect_audio=True)


def test_failed_verification_deletes_the_file(tmp_path, source, config, fake_ffmpeg, monkeypatch):
    monkeypatch.setattr(video_cutter, "probe_video", lambda path: make_info(path, 10.0))
    out = tmp_path / "o.mp4"
    with pytest.raises(CutVerificationError):
        cut_clip(source, 0, 60, out, config, runner=FakeRunner())
    assert not out.exists()
    assert list(tmp_path.glob("*.part.mp4")) == []


# --- real FFmpeg ----------------------------------------------------------------------

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg/ffprobe not installed"
)


@pytest.fixture(scope="module")
def real_video(tmp_path_factory):
    """A 70-second 640x360 test video with a tone, keyframes only every 10 s."""
    path = tmp_path_factory.mktemp("real") / "source.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=25:duration=70",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=70",
            "-c:v", "libx264", "-preset", "ultrafast", "-g", "250", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(path),
        ],
        check=True,
    )
    return path


@pytest.fixture
def fast_config():
    config = AppConfig()
    config.export.preset = "ultrafast"
    return config


@needs_ffmpeg
def test_real_cut_has_exact_length_and_audio(real_video, tmp_path, fast_config):
    info = probe_video(real_video)
    out = tmp_path / "clip.mp4"
    # Start 23.4 s is far from a keyframe: a stream copy would be wrong by many seconds.
    result = cut_clip(real_video, 23.4, 53.4, out, fast_config, source_info=info)
    cut = probe_video(out)
    assert cut.duration_seconds == pytest.approx(30.0, abs=0.3)
    assert cut.has_audio
    assert cut.video_codec == "h264"
    assert (cut.width, cut.height) == (640, 360)
    assert result.has_audio and result.size_bytes > 0


@needs_ffmpeg
def test_real_cut_of_missing_range_is_refused(real_video, tmp_path, fast_config):
    info = probe_video(real_video)
    with pytest.raises(SourceVideoError):
        cut_clip(real_video, 65, 125, tmp_path / "x.mp4", fast_config, source_info=info)


@needs_ffmpeg
def test_real_ffmpeg_error_is_reported(tmp_path, fast_config):
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"this is not a video")
    out = tmp_path / "o.mp4"
    with pytest.raises(VideoCutError):
        cut_clip(bad, 0, 30, out, fast_config)
    assert not out.exists()
    assert list(tmp_path.glob("*.part.mp4")) == []