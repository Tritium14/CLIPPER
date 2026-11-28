"""Exception types for the optimization modules."""

from __future__ import annotations


class DurationError(ValueError):
    """A clip duration breaks the configured limits."""


class RefinedClipStoreError(Exception):
    """A refined-clips file could not be written or read."""