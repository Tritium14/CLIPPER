"""Exception types for the processing modules (cutting, cropping, and subtitles)."""

from __future__ import annotations


class VideoCutError(Exception):
    """A clip could not be cut. Base class for the errors below."""


class FFmpegNotFoundError(VideoCutError):
    """The ffmpeg program is not installed or not on PATH."""


class SourceVideoError(VideoCutError):
    """The source video is missing, unreadable, or does not contain the requested time range."""


class CutVerificationError(VideoCutError):
    """FFmpeg finished, but the resulting file failed the length or audio check."""


class SubtitleError(VideoCutError):
    """Subtitles for a clip could not be built (no transcript text in range, or the file could not be written).

    A subclass of VideoCutError so a batch records the clip as failed and carries on.
    """
