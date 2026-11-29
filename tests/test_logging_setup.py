"""Tests for the compact console log format."""

import logging

from logging_setup import ConsoleFormatter


def record(level, message, name="intelligent_shorts.test"):
    return logging.LogRecord(name, level, __file__, 1, message, None, None)


def test_info_is_just_the_message():
    assert ConsoleFormatter().format(record(logging.INFO, "Downloading video")) == "Downloading video"


def test_warning_and_error_are_labelled():
    fmt = ConsoleFormatter()
    assert fmt.format(record(logging.WARNING, "slow")) == "Warning: slow"
    assert fmt.format(record(logging.ERROR, "broken")) == "Error: broken"


def test_debug_shows_the_source_module():
    assert ConsoleFormatter().format(record(logging.DEBUG, "x")) == "[debug] intelligent_shorts.test: x"


def test_no_timestamp_or_level_columns_on_the_console():
    line = ConsoleFormatter().format(record(logging.INFO, "hello"))
    assert "|" not in line and "INFO" not in line
