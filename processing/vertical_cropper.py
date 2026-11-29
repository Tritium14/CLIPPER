"""Turns a clip of a landscape (or any) video into a full-frame 9:16 vertical clip (Stage 8).

The clip is cut from the ORIGINAL source and formatted in one FFmpeg pass, so the
video is encoded once. Since Stage 9 the burned-in subtitle filter is appended to the
same graph (pass subtitle_file), so cutting, formatting and subtitling are still one encode.

Rules (from the project specification): never stretch or squash, never leave black
bars, fill the whole 1080x1920 frame, blurred backgrounds are allowed.

Crop modes (vertical.crop_mode):
  center_crop        scale to cover the frame, then crop the centre.
  blurred_background an enlarged, blurred copy fills the frame; the original, scaled
                     proportionally, is placed on top.
  auto               center_crop for sources that are already close to vertical,
                     blurred_background for everything else (landscape, square).

New strategies (for example subject-aware cropping) are added by writing a builder
function and registering it in _MODE_BUILDERS; nothing else has to change.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from config import AppConfig, VerticalConfig
from input.video_probe import VideoInfo, probe_video
from processing.ffmpeg_runner import ProgressCallback, run_ffmpeg
from processing.subtitle_renderer import ass_filter_expression
from processing.video_cutter import CutResult, Runner, build_encode_options, run_clip_encode

logger = logging.getLogger(__name__)

# 'auto' uses center_crop when the source is at most this much wider than 9:16.
AUTO_CENTER_CROP_MAX_RATIO = 1.15
# The blurred background is computed at 1/BLUR_DOWNSCALE size and scaled back up.
# That is much cheaper than blurring a full-size frame and looks just as smooth.
BLUR_DOWNSCALE = 4
# Converts the 0-100 blur setting to a full-size blur radius in pixels (30 -> 20 px).
BLUR_RADIUS_PER_POINT = 2 / 3

OUTPUT_LABEL = "vout"
# Label between the vertical formatting and the subtitle filter (only used with subtitles).
UNSUBTITLED_LABEL = "vplain"


@dataclass(frozen=True)
class VerticalPlan:
    """The decisions made for one source: useful for logging and for tests."""

    mode: str
    width: int
    height: int
    foreground_width: int = 0
    foreground_height: int = 0


def _even(value: float) -> int:
    """Round down to an even whole number of at least 2 (H.264 needs even sizes)."""
    return max(int(value) // 2 * 2, 2)


def resolve_crop_mode(configured: str, source_width: int, source_height: int, target_width: int, target_height: int) -> str:
    """Turn 'auto' into a concrete mode; other values are returned unchanged."""
    if configured != "auto":
        return configured
    source_ratio = source_width / source_height
    target_ratio = target_width / target_height
    if source_ratio <= target_ratio * AUTO_CENTER_CROP_MAX_RATIO:
        return "center_crop"
    return "blurred_background"


def _foreground_size(source_width: int, source_height: int, vertical: VerticalConfig) -> tuple:
    """Size of the foreground video: the largest proportional fit inside the allowed box."""
    box_w = vertical.width * vertical.foreground_scale
    box_h = vertical.height * vertical.foreground_scale
    ratio = min(box_w / source_width, box_h / source_height)

    def nearest_even(value: float, limit: float) -> int:
        # Nearest even size (smallest aspect error), but never larger than the box.
        return min(max(round(value / 2) * 2, 2), _even(limit))

    return nearest_even(source_width * ratio, box_w), nearest_even(source_height * ratio, box_h)


def _build_center_crop(vertical: VerticalConfig, source_width: int, source_height: int, fps: int, input_label: str) -> str:
    w, h = vertical.width, vertical.height
    return (
        f"[{input_label}]fps={fps},"
        f"scale={w}:{h}:force_original_aspect_ratio=increase,"
        f"crop={w}:{h},setsar=1"
    )


def _overlay_y(vertical: VerticalConfig) -> str:
    """FFmpeg overlay y expression. A positive offset moves the foreground down."""
    base = {"center": "(H-h)/2", "top": "0", "bottom": "H-h"}[vertical.foreground_position]
    offset = vertical.foreground_offset_px
    return f"{base}{offset:+d}" if offset else base


def _build_blurred_background(
    vertical: VerticalConfig, source_width: int, source_height: int, fps: int, input_label: str
) -> str:
    w, h = vertical.width, vertical.height
    q = BLUR_DOWNSCALE
    small_w, small_h = _even(w / q), _even(h / q)  # size of the small background
    cover_w, cover_h = _even(small_w * vertical.background_scale), _even(small_h * vertical.background_scale)
    fg_w, fg_h = _foreground_size(source_width, source_height, vertical)

    blur = ""
    if vertical.background_blur > 0:
        radius = max(1, round(vertical.background_blur * BLUR_RADIUS_PER_POINT / q))
        blur = f"boxblur=luma_radius={radius}:luma_power=2:chroma_radius={radius}:chroma_power=2,"

    return (
        f"[{input_label}]fps={fps},split=2[bgsrc][fgsrc];"
        f"[bgsrc]scale={cover_w}:{cover_h}:force_original_aspect_ratio=increase,"
        f"crop={small_w}:{small_h},{blur}scale={w}:{h},setsar=1[bg];"
        f"[fgsrc]scale={fg_w}:{fg_h}[fg];"
        f"[bg][fg]overlay=x=(W-w)/2:y={_overlay_y(vertical)},setsar=1"
    )


# Mode name -> function(vertical, source_width, source_height, fps, input_label) -> graph text.
# The graph's last filter must be unlabelled; the caller appends the pixel format and label.
_MODE_BUILDERS: Dict[str, Callable[..., str]] = {
    "center_crop": _build_center_crop,
    "blurred_background": _build_blurred_background,
}


def plan_vertical(source: VideoInfo, vertical: VerticalConfig) -> VerticalPlan:
    """Decide the crop mode (resolving 'auto') and the foreground size for a source."""
    mode = resolve_crop_mode(vertical.crop_mode, source.width, source.height, vertical.width, vertical.height)
    if mode == "blurred_background":
        fg_w, fg_h = _foreground_size(source.width, source.height, vertical)
        return VerticalPlan(mode, vertical.width, vertical.height, fg_w, fg_h)
    return VerticalPlan(mode, vertical.width, vertical.height)


def build_vertical_filtergraph(
    source: VideoInfo,
    config: AppConfig,
    input_label: str = "0:v",
    output_label: str = OUTPUT_LABEL,
    subtitle_file: Optional[Path] = None,
) -> str:
    """Build the FFmpeg -filter_complex text that produces the vertical video as [output_label].

    The frame rate and pixel format come from the export settings. With subtitle_file
    (an ASS file made by subtitle_renderer) the subtitles are burned into the finished
    1080x1920 frame by an ``ass`` filter at the end of the same graph.
    """
    plan = plan_vertical(source, config.vertical)
    builder = _MODE_BUILDERS.get(plan.mode)
    if builder is None:
        raise ValueError(f"Unknown crop mode '{plan.mode}'.")
    graph = builder(config.vertical, source.width, source.height, config.export.fps, input_label)
    # Convert to the export pixel format as the last step, then label the result.
    if subtitle_file is None:
        return f"{graph},format={config.export.pixel_format}[{output_label}]"
    return (
        f"{graph},format={config.export.pixel_format}[{UNSUBTITLED_LABEL}];"
        f"[{UNSUBTITLED_LABEL}]{ass_filter_expression(subtitle_file)}[{output_label}]"
    )


def build_vertical_command(
    ffmpeg: str,
    source: Path,
    start: float,
    duration: float,
    output: Path,
    config: AppConfig,
    source_info: VideoInfo,
    include_audio: bool = True,
    subtitle_file: Optional[Path] = None,
) -> List[str]:
    """FFmpeg arguments that cut [start, start+duration) from the source and format it 9:16.

    -ss comes before -i (fast, accurate seek); the filter graph runs on the cut range only.
    Because of that seek, the output clock starts at 0 at the clip start, which is exactly
    what the subtitle times (relative to the clip start) expect.
    """
    command = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-loglevel", "error",
        "-ss", f"{start:.3f}",
        "-i", str(source),
        "-t", f"{duration:.3f}",
        "-filter_complex", build_vertical_filtergraph(source_info, config, subtitle_file=subtitle_file),
        "-map", f"[{OUTPUT_LABEL}]",
    ]
    if include_audio:
        command += ["-map", "0:a:0?"]
    command += build_encode_options(config, duration, include_audio)
    command += [str(output)]
    return command


def render_vertical_clip(
    source: Path,
    start: float,
    end: float,
    output: Path,
    config: AppConfig,
    source_info: Optional[VideoInfo] = None,
    runner: Runner = run_ffmpeg,
    verify: bool = True,
    progress: Optional[ProgressCallback] = None,
    subtitle_file: Optional[Path] = None,
) -> CutResult:
    """Cut source[start:end] and write it as a vertical clip of exactly width x height.

    With subtitle_file (an .ass file whose times are relative to the clip start) the
    subtitles are burned in during the same encode.

    Uses the same safeguards as cut_clip (duration limit before and after, temporary
    file, FFmpeg errors logged and raised, output verified) and additionally checks
    that the result has the configured frame size.

    Raises:
        SourceVideoError, DurationError, FFmpegNotFoundError, VideoCutError,
        CutVerificationError: as for cut_clip.
    """
    source = Path(source)
    if source_info is None:
        source_info = probe_video(source)  # needed for the frame size; raises VideoProbeError

    vertical = config.vertical
    plan = plan_vertical(source_info, vertical)
    logger.info(
        "Vertical format: %s, source %dx%d -> %dx%d",
        plan.mode, source_info.width, source_info.height, vertical.width, vertical.height,
    )

    def factory(ffmpeg: str, temp_output: Path, clip_start: float, duration: float, audio: bool) -> List[str]:
        return build_vertical_command(
            ffmpeg, source, clip_start, duration, temp_output, config, source_info,
            include_audio=audio, subtitle_file=subtitle_file,
        )

    return run_clip_encode(
        source, start, end, output, config, factory,
        source_info=source_info, runner=runner, verify=verify, progress=progress,
        expected_size=(vertical.width, vertical.height),
    )
