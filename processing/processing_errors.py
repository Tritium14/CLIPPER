"""Exception types for the processing modules (cutting now; cropping and subtitles later)."""

from __future__ import annotations


class VideoCutError(Exception):
    """A clip could not be cut. Base class for the errors below."""


class FFmpegNotFoundError(VideoCutError):
    """The ffmpeg program is not installed or not on PATH."""


class SourceVideoError(VideoCutError):
    """The source video is missing, unreadable, or does not contain the requested time range."""


class CutVerificationError(VideoCutError):
    """FFmpeg finished, but the resulting file failed the length or audio check."""
