"""Tests for processing/vertical_cropper.py (filter graph, command, and real renders)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from config import AppConfig, ConfigError
from input.video_probe import VideoInfo, probe_video
from processing import video_cutter
from processing.processing_errors import CutVerificationError
from processing.vertical_cropper import (
    build_vertical_command,
    build_vertical_filtergraph,
    plan_vertical,
    render_vertical_clip,
    resolve_crop_mode,
)


def info(width, height, audio="aac", duration=100.0):
    return VideoInfo(
        path=Path("src.mp4"), duration_seconds=duration, width=width, height=height, fps=30.0,
        video_codec="h264", audio_codec=audio, rotation=0, size_bytes=1000,
    )


@pytest.fixture
def config():
    return AppConfig()


# --- mode selection ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "width,height,expected",
    [(1920, 1080, "blurred_background"), (1080, 1080, "blurred_background"),
     (1080, 1350, "blurred_background"), (1080, 1920, "center_crop"), (720, 1280, "center_crop")],
)
def test_auto_mode_choice(width, height, expected):
    assert resolve_crop_mode("auto", width, height, 1080, 1920) == expected


def test_explicit_mode_is_never_overridden():
    assert resolve_crop_mode("center_crop", 1920, 1080, 1080, 1920) == "center_crop"
    assert resolve_crop_mode("blurred_background", 1080, 1920, 1080, 1920) == "blurred_background"


# --- filter graph -----------------------------------------------------------------------


def test_center_crop_graph_covers_then_crops(config):
    config.vertical.crop_mode = "center_crop"
    graph = build_vertical_filtergraph(info(1920, 1080), config)
    assert "scale=1080:1920:force_original_aspect_ratio=increase" in graph
    assert "crop=1080:1920" in graph
    assert graph.startswith("[0:v]fps=30,")
    assert graph.endswith("format=yuv420p[vout]")
    assert "overlay" not in graph and "pad" not in graph  # no black bars


def test_blurred_graph_has_blurred_background_and_centered_foreground(config):
    config.vertical.crop_mode = "blurred_background"
    graph = build_vertical_filtergraph(info(1920, 1080), config)
    assert "split=2" in graph and "boxblur" in graph
    assert "overlay=x=(W-w)/2:y=(H-h)/2" in graph
    assert "scale=1080:608[fg]" in graph  # proportional: 1920x1080 -> 1080x607.5, nearest even
    assert "pad=" not in graph


def test_blur_zero_removes_the_blur_filter(config):
    config.vertical.crop_mode = "blurred_background"
    config.vertical.background_blur = 0
    assert "boxblur" not in build_vertical_filtergraph(info(1920, 1080), config)


def test_stronger_blur_uses_a_bigger_radius(config):
    config.vertical.crop_mode = "blurred_background"

    def radius(strength):
        config.vertical.background_blur = strength
        return int(re.search(r"luma_radius=(\d+)", build_vertical_filtergraph(info(1920, 1080), config)).group(1))

    assert radius(10) < radius(30) < radius(100)


def test_foreground_scale_shrinks_the_foreground_proportionally(config):
    config.vertical.crop_mode = "blurred_background"
    config.vertical.foreground_scale = 0.5
    plan = plan_vertical(info(1920, 1080), config.vertical)
    assert (plan.foreground_width, plan.foreground_height) == (540, 304)
    assert abs(plan.foreground_width / plan.foreground_height - 1920 / 1080) < 0.01


def test_portrait_source_in_blurred_mode_fits_inside_the_frame(config):
    config.vertical.crop_mode = "blurred_background"
    plan = plan_vertical(info(1080, 1920), config.vertical)
    assert plan.foreground_width <= 1080 and plan.foreground_height <= 1920


@pytest.mark.parametrize(
    "position,offset,expected",
    [("center", 0, "y=(H-h)/2,"), ("top", 0, "y=0,"), ("bottom", 0, "y=H-h,"),
     ("center", 50, "y=(H-h)/2+50,"), ("top", 100, "y=0+100,"), ("bottom", -30, "y=H-h-30,")],
)
def test_foreground_position(config, position, offset, expected):
    config.vertical.crop_mode = "blurred_background"
    config.vertical.foreground_position = position
    config.vertical.foreground_offset_px = offset
    assert expected in build_vertical_filtergraph(info(1920, 1080), config)


def test_background_scale_enlarges_the_background(config):
    config.vertical.crop_mode = "blurred_background"
    config.vertical.background_scale = 2.0
    assert "scale=540:960:force_original_aspect_ratio=increase,crop=270:480" in build_vertical_filtergraph(
        info(1920, 1080), config
    )


def test_fps_and_pixel_format_come_from_export_settings(config):
    config.export.fps = 24
    graph = build_vertical_filtergraph(info(1920, 1080), config)
    assert "fps=24" in graph


# --- command ----------------------------------------------------------------------------


def test_command_shape(config):
    command = build_vertical_command("ffmpeg", Path("in.mp4"), 12.5, 30.0, Path("out.mp4"), config, info(1920, 1080))
    assert isinstance(command, list)
    assert command.index("-ss") < command.index("-i") < command.index("-filter_complex")
    assert command[command.index("-map") + 1] == "[vout]"
    assert "0:a:0?" in command
    assert command[-1] == "out.mp4"


def test_command_fades_audio_out(config):
    command = build_vertical_command("ffmpeg", Path("in.mp4"), 0, 30.0, Path("out.mp4"), config, info(1920, 1080))
    audio_filter = command[command.index("-af") + 1]
    assert "afade=t=out:st=29.600:d=0.400" in audio_filter
    assert "afade=t=in" in audio_filter


# --- verification of size ---------------------------------------------------------------


def test_wrong_output_size_fails_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(video_cutter, "probe_video", lambda path: info(1920, 1080, duration=30.0))
    with pytest.raises(CutVerificationError, match="1080x1920"):
        video_cutter.verify_cut(tmp_path / "x.mp4", 30.0, True, expected_size=(1080, 1920))


# --- real FFmpeg ------------------------------------------------------------------------

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg/ffprobe not installed"
)


@pytest.fixture(scope="module")
def landscape(tmp_path_factory):
    path = tmp_path_factory.mktemp("land") / "land.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "testsrc=size=640x360:rate=25:duration=40",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=40",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )
    return path


@pytest.fixture
def fast_config():
    config = AppConfig()
    config.export.preset = "ultrafast"
    config.durations.min_seconds = 2.0  # short test clips
    return config


def _psnr(output: Path, source: Path, crop: str, scale: str, start: float) -> float:
    """PSNR between a region of the output and the matching scaled source frames."""
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-y", "-i", str(output), "-ss", str(start), "-i", str(source),
         "-lavfi", f"[0:v]{crop},setpts=PTS-STARTPTS[a];[1:v]scale={scale},setpts=PTS-STARTPTS[b];[a][b]psnr",
         "-frames:v", "10", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    match = re.search(r"average:(\S+)", result.stderr)
    assert match, result.stderr[-500:]
    return float("inf") if match.group(1) == "inf" else float(match.group(1))


@needs_ffmpeg
@pytest.mark.parametrize("mode", ["center_crop", "blurred_background", "auto"])
def test_real_render_is_exactly_1080_by_1920_with_audio(landscape, tmp_path, fast_config, mode):
    fast_config.vertical.crop_mode = mode
    out = tmp_path / "v.mp4"
    result = render_vertical_clip(landscape, 5.3, 8.8, out, fast_config)
    probed = probe_video(out)
    assert (probed.width, probed.height) == (1080, 1920)
    assert probed.duration_seconds == pytest.approx(3.5, abs=0.4)
    assert probed.has_audio and probed.video_codec == "h264"
    assert probed.fps == pytest.approx(30.0, abs=0.1)
    assert (result.width, result.height) == (1080, 1920)


@needs_ffmpeg
def test_real_blurred_render_does_not_distort_the_foreground(landscape, tmp_path, fast_config):
    fast_config.vertical.crop_mode = "blurred_background"
    out = tmp_path / "v.mp4"
    render_vertical_clip(landscape, 5.0, 8.0, out, fast_config)
    # Foreground is 1080x608 centred: top row (1920-608)/2 = 656.
    score = _psnr(out, landscape, "crop=1080:608:0:656", "1080:608", 5.0)
    assert score > 25, f"foreground differs from the scaled source (PSNR {score:.1f})"


@needs_ffmpeg
def test_real_center_crop_does_not_distort(landscape, tmp_path, fast_config):
    fast_config.vertical.crop_mode = "center_crop"
    out = tmp_path / "v.mp4"
    render_vertical_clip(landscape, 5.0, 8.0, out, fast_config)
    # Source scaled to cover: 640x360 -> 3413x1920; the centre 1080 columns start at x=1166.
    score = _psnr(out, landscape, "crop=1080:1920:0:0", "3413:1920,crop=1080:1920:1166:0", 5.0)
    assert score > 25, f"centre crop differs from the scaled source (PSNR {score:.1f})"


@needs_ffmpeg
def test_real_render_reports_progress(landscape, tmp_path, fast_config):
    calls = []
    render_vertical_clip(landscape, 0, 4, tmp_path / "v.mp4", fast_config, progress=lambda d, t: calls.append((d, t)))
    assert calls, "no progress was reported"
    assert all(total == pytest.approx(4.0) for _, total in calls)
    positions = [done for done, _ in calls]
    assert positions == sorted(positions)
    assert positions[-1] > 2.5


@needs_ffmpeg
def test_real_audio_fades_to_silence_at_the_end(landscape, tmp_path, fast_config):
    fast_config.export.audio_fade_out_seconds = 0.5
    out = tmp_path / "v.mp4"
    render_vertical_clip(landscape, 2, 6, out, fast_config)
    levels = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(out), "-af", "atrim=start=3.85,volumedetect", "-vn", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    body = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(out), "-af", "atrim=start=1:end=2,volumedetect", "-vn", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    tail_max = float(re.search(r"max_volume: (-?[\d.]+) dB", levels).group(1))
    body_max = float(re.search(r"max_volume: (-?[\d.]+) dB", body).group(1))
    assert tail_max < body_max - 3  # the last 0.15 s is clearly quieter than the body


# --- config validation ------------------------------------------------------------------


def test_fade_settings_are_validated():
    config = AppConfig()
    config.export.audio_fade_out_seconds = -1
    with pytest.raises(ConfigError):
        config.validate()
    config.export.audio_fade_out_seconds = 0.4
    config.export.audio_fade_in_seconds = 5
    with pytest.raises(ConfigError):
        config.validate()


# --- subtitles (Stage 9): same single encode ----------------------------------------------


def test_graph_without_subtitles_is_unchanged(config):
    graph = build_vertical_filtergraph(info(1920, 1080), config)
    assert graph.endswith("format=yuv420p[vout]") and "ass=" not in graph


def test_subtitle_filter_is_chained_onto_the_vertical_graph(config):
    graph = build_vertical_filtergraph(info(1920, 1080), config, subtitle_file=Path("temp/subtitles/a.ass"))
    assert graph.endswith("format=yuv420p[vplain];[vplain]ass=filename=temp/subtitles/a.ass[vout]")


def test_subtitle_command_is_still_one_encode(config):
    command = build_vertical_command(
        "ffmpeg", Path("src.mp4"), 10.0, 30.0, Path("out.mp4"), config, info(1920, 1080),
        subtitle_file=Path("a.ass"),
    )
    assert command.count("-i") == 1 and "-filter_complex" in command
    assert "ass=filename=a.ass" in command[command.index("-filter_complex") + 1]
    assert command[command.index("-map") + 1] == "[vout]"
