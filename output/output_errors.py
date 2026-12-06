"""Exception types for the output modules (CSV clip database and later file management)."""

from __future__ import annotations


class CsvDatabaseError(Exception):
    """The clip CSV database could not be read or written.

    Typical causes: the file is open in Excel (Windows locks it), the folder is
    read-only, or the disk is full. The message says what to do about it.
    """


class FileExportError(Exception):
    """A finished clip could not be copied into the output folder."""
