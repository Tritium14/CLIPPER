"""Cuts one time range out of a source video with FFmpeg (Stage 7).

Accuracy: the clip is re-encoded, not stream-copied. Stream copy can only start on
a keyframe, which would move the start by up to several seconds. With -ss placed
before -i FFmpeg seeks quickly to the nearest earlier keyframe and then decodes
and discards frames up to the exact start, so the cut is frame accurate.

This module only cuts. Vertical formatting and subtitles (Stages 8 and 9) are
meant to be added to the same FFmpeg pass later, so build_cut_command() is kept
separate from the code that runs it.

All FFmpeg calls use argument lists, never shell strings.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from analysis.candidate_store import safe_name
from config import AppConfig
from input.video_probe import VideoInfo, probe_video
from input.input_errors import VideoProbeError
from optimization.duration_validator import require_exportable_duration
from optimization.optimization_errors import DurationError
from processing.ffmpeg_runner import ProgressCallback, run_ffmpeg
from processing.processing_errors import (
    CutVerificationError,
    FFmpegNotFoundError,
    SourceVideoError,
    VideoCutError,
)

logger = logging.getLogger(__name__)

# How far the cut file's length may differ from the requested length (seconds).
# Re-encoding rounds to whole frames and audio packets, so a small gap is normal.
DURATION_TOLERANCE_SECONDS = 0.5
# A start/end this close to (or past) the end of the source is clamped to it.
SOURCE_END_TOLERANCE_SECONDS = 1.0
# Maximum time FFmpeg may run for one clip.
FFMPEG_TIMEOUT_SECONDS = 900
# Number of FFmpeg stderr lines kept in an error message.
STDERR_TAIL_LINES = 15

Runner = Callable[..., "subprocess.CompletedProcess[str]"]
# Builds the FFmpeg command: (ffmpeg, temp_output, start, duration, include_audio) -> argument list.
CommandFactory = Callable[[str, Path, float, float, bool], List[str]]


@dataclass(frozen=True)
class CutResult:
    """Outcome of a successful cut."""

    path: Path
    start: float  # start used in the source video (seconds)
    end: float  # end used in the source video (seconds)
    requested_duration: float
    actual_duration: float  # measured on the cut file
    has_audio: bool
    size_bytes: int
    width: int = 0  # measured on the cut file (0 if not verified)
    height: int = 0


def find_ffmpeg() -> str:
    """Return the path of the ffmpeg program.

    Raises:
        FFmpegNotFoundError: if ffmpeg is not on PATH.
    """
    found = shutil.which("ffmpeg")
    if not found:
        raise FFmpegNotFoundError(
            "ffmpeg was not found on PATH. Install FFmpeg, open a new terminal, and run "
            "'python main.py --check'."
        )
    return found


def cut_filename(
    stem: str, rank: int, start: float, end: float, container: str = "mp4", tag: str = ""
) -> str:
    """A filesystem-safe name such as 'my_video_rank01_0125-0310.mp4' (times in whole seconds).

    An optional tag is appended before the extension, e.g. 'my_video_rank01_0125-0310_9x16.mp4'.
    """
    suffix = f"_{safe_name(tag)}" if tag else ""
    prefix = f"{safe_name(stem)}_" if stem.strip() else ""
    return f"{prefix}rank{rank:02d}_{int(start):04d}-{int(round(end)):04d}{suffix}.{container}"


def audio_fade_filter(duration: float, config: AppConfig) -> str:
    """FFmpeg audio filter for the configured fade-in and fade-out, or '' if both are off.

    Each fade is limited to a quarter of the clip so a short clip is never mostly fade.
    """
    export = config.export
    limit = duration / 4
    fade_in = min(export.audio_fade_in_seconds, limit)
    fade_out = min(export.audio_fade_out_seconds, limit)
    parts = []
    if fade_in > 0:
        parts.append(f"afade=t=in:st=0:d={fade_in:.3f}")
    if fade_out > 0:
        parts.append(f"afade=t=out:st={max(duration - fade_out, 0):.3f}:d={fade_out:.3f}")
    return ",".join(parts)


def build_encode_options(config: AppConfig, duration: float, include_audio: bool = True) -> List[str]:
    """The encoder options shared by every render (cut, vertical, and later subtitles)."""
    export = config.export
    options = [
        "-c:v", export.video_codec,
        "-preset", export.preset,
        "-crf", str(export.crf),
        "-pix_fmt", export.pixel_format,
    ]
    if include_audio:
        fade = audio_fade_filter(duration, config)
        if fade:
            options += ["-af", fade]
        options += ["-c:a", export.audio_codec, "-b:a", export.audio_bitrate]
    options += ["-movflags", "+faststart"]
    return options


def build_cut_command(
    ffmpeg: str,
    source: Path,
    start: float,
    duration: float,
    output: Path,
    config: AppConfig,
    include_audio: bool = True,
) -> List[str]:
    """Build the FFmpeg argument list for one accurate cut.

    -ss comes before -i (fast seek) and -t sets the length. The first video stream
    is always used; the first audio stream is used if there is one.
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
        "-map", "0:v:0",
    ]
    if include_audio:
        command += ["-map", "0:a:0?"]  # '?' = do not fail if the source has no audio
    command += build_encode_options(config, duration, include_audio)
    command += [str(output)]
    return command


def _tail(text: str, lines: int = STDERR_TAIL_LINES) -> str:
    kept = [line for line in (text or "").strip().splitlines() if line.strip()]
    return "\n".join(kept[-lines:])


def _remove_quietly(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("Could not remove %s: %s", path, exc)


def _check_source(source: Path, start: float, end: float, source_info: Optional[VideoInfo]) -> float:
    """Validate the source file and range. Returns the end time to use (may be clamped)."""
    if not source.exists():
        raise SourceVideoError(f"Source video not found: {source}")
    if not source.is_file():
        raise SourceVideoError(f"Source video is not a file: {source}")
    if start < 0:
        raise SourceVideoError(f"Clip start cannot be negative ({start:.3f}s).")
    if source_info is None:
        return end

    total = source_info.duration_seconds
    if start >= total:
        raise SourceVideoError(
            f"Clip starts at {start:.1f}s but the source video is only {total:.1f}s long."
        )
    if end > total:
        if end - total > SOURCE_END_TOLERANCE_SECONDS:
            raise SourceVideoError(
                f"Clip ends at {end:.1f}s but the source video is only {total:.1f}s long."
            )
        logger.warning("Clip end %.3fs is past the source end; clamped to %.3fs.", end, total)
        return total
    return end


def verify_cut(
    output: Path,
    requested_duration: float,
    expect_audio: bool,
    tolerance: float = DURATION_TOLERANCE_SECONDS,
    expected_size: Optional[Tuple[int, int]] = None,
) -> VideoInfo:
    """Probe the cut file and confirm its length, audio, and (optionally) exact frame size.

    Raises:
        CutVerificationError: if the file cannot be read, has the wrong length, or lacks audio.
    """
    try:
        info = probe_video(output)
    except VideoProbeError as exc:
        raise CutVerificationError(f"The cut file cannot be read back: {exc}") from exc
    difference = abs(info.duration_seconds - requested_duration)
    if difference > tolerance:
        raise CutVerificationError(
            f"Cut length {info.duration_seconds:.2f}s differs from the requested "
            f"{requested_duration:.2f}s by {difference:.2f}s (allowed {tolerance:.2f}s)."
        )
    if expect_audio and not info.has_audio:
        raise CutVerificationError("The source has audio but the cut file has none.")
    if expected_size is not None and (info.width, info.height) != tuple(expected_size):
        raise CutVerificationError(
            f"Output is {info.width}x{info.height} but {expected_size[0]}x{expected_size[1]} was expected."
        )
    return info


def run_clip_encode(
    source: Path,
    start: float,
    end: float,
    output: Path,
    config: AppConfig,
    command_factory: CommandFactory,
    source_info: Optional[VideoInfo] = None,
    runner: Runner = run_ffmpeg,
    verify: bool = True,
    progress: Optional[ProgressCallback] = None,
    expected_size: Optional[Tuple[int, int]] = None,
) -> CutResult:
    """Validate, encode one clip through FFmpeg, verify it, and move it into place.

    This is the shared safe path used by cut_clip (Stage 7) and the vertical renderer
    (Stage 8). The duration is checked against the configured limits (200 s absolute
    maximum) in Python before FFmpeg starts and again on the finished file. FFmpeg
    writes to a temporary file that is renamed only after it succeeds, so a failed
    run never leaves a broken clip behind. An existing file at output is replaced.

    Args:
        command_factory: builds the FFmpeg argument list for this clip.
        progress: optional callback (seconds_done, total_seconds) for an ETA display.
        expected_size: if given, the output must have exactly this width and height.

    Raises:
        SourceVideoError, DurationError, FFmpegNotFoundError, VideoCutError,
        CutVerificationError: see cut_clip.
    """
    source = Path(source)
    output = Path(output)

    end = _check_source(source, start, end, source_info)
    duration = require_exportable_duration(start, end, config.durations)  # raises DurationError

    ffmpeg = find_ffmpeg()
    expect_audio = source_info.has_audio if source_info is not None else True
    temp_output = output.with_name(output.stem + ".part" + output.suffix)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise VideoCutError(f"Cannot create output folder '{output.parent}': {exc}") from exc

    command = command_factory(ffmpeg, temp_output, start, duration, expect_audio)
    logger.info("Encoding %.3f-%.3fs (%.1fs) from %s", start, end, duration, source.name)
    logger.debug("FFmpeg command: %s", command)

    try:
        completed = runner(
            command, timeout=FFMPEG_TIMEOUT_SECONDS, expected_duration=duration, on_progress=progress
        )
    except FileNotFoundError as exc:
        raise FFmpegNotFoundError(f"Could not start ffmpeg: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        _remove_quietly(temp_output)
        raise VideoCutError(f"FFmpeg did not finish within {FFMPEG_TIMEOUT_SECONDS} seconds.") from exc
    except OSError as exc:
        _remove_quietly(temp_output)
        raise VideoCutError(f"Could not run ffmpeg: {exc}") from exc

    if completed.returncode != 0:
        stderr = _tail(completed.stderr or "")
        logger.error("FFmpeg failed (exit %s) on %s:\n%s", completed.returncode, source.name, stderr)
        _remove_quietly(temp_output)
        raise VideoCutError(f"FFmpeg failed with exit code {completed.returncode}:\n{stderr}")

    if not temp_output.exists() or temp_output.stat().st_size == 0:
        _remove_quietly(temp_output)
        raise VideoCutError("FFmpeg reported success but produced no output file.")

    actual_duration = duration
    has_audio = expect_audio
    width = height = 0
    if verify:
        try:
            info = verify_cut(temp_output, duration, expect_audio, expected_size=expected_size)
        except CutVerificationError:
            _remove_quietly(temp_output)
            raise
        actual_duration = info.duration_seconds
        has_audio = info.has_audio
        width, height = info.width, info.height

    try:
        temp_output.replace(output)
    except OSError as exc:
        _remove_quietly(temp_output)
        raise VideoCutError(f"Cannot move the finished clip to '{output}': {exc}") from exc

    # Re-check the hard maximum on the file that will actually be used. Only the upper
    # limit is rechecked: the measured length can differ slightly from the request.
    if actual_duration > config.durations.absolute_max_seconds + DURATION_TOLERANCE_SECONDS:
        _remove_quietly(output)
        raise DurationError(
            f"Clip file is {actual_duration:.1f}s, over the {config.durations.absolute_max_seconds:.0f}s maximum."
        )

    size = output.stat().st_size
    logger.info("Clip written: %s (%.2fs, %.1f MB)", output, actual_duration, size / 1_048_576)
    return CutResult(
        path=output,
        start=start,
        end=end,
        requested_duration=duration,
        actual_duration=actual_duration,
        has_audio=has_audio,
        size_bytes=size,
        width=width,
        height=height,
    )


def cut_clip(
    source: Path,
    start: float,
    end: float,
    output: Path,
    config: AppConfig,
    source_info: Optional[VideoInfo] = None,
    runner: Runner = run_ffmpeg,
    verify: bool = True,
    progress: Optional[ProgressCallback] = None,
) -> CutResult:
    """Cut source[start:end] into output (an MP4, original frame size) and verify the result.

    Args:
        source: the source video.
        start, end: seconds in the source video.
        output: where to write the clip.
        config: application configuration (durations and export settings are used).
        source_info: probed source metadata; enables range clamping and the audio check.
        runner: FFmpeg runner replacement, for tests.
        verify: probe the result and check length and audio.
        progress: optional (seconds_done, total_seconds) callback for an ETA display.

    Raises:
        SourceVideoError: source missing or range outside the source.
        DurationError: the clip breaks the configured duration limits.
        FFmpegNotFoundError: ffmpeg is not installed.
        VideoCutError: FFmpeg failed, timed out, or produced no file.
        CutVerificationError: the result failed verification.
    """

    def factory(ffmpeg: str, temp_output: Path, clip_start: float, duration: float, audio: bool) -> List[str]:
        return build_cut_command(ffmpeg, Path(source), clip_start, duration, temp_output, config, include_audio=audio)

    return run_clip_encode(
        source, start, end, output, config, factory,
        source_info=source_info, runner=runner, verify=verify, progress=progress,
    )
