"""Tests for input/source_folders.py (per-video folder names)."""

import json
from pathlib import Path

import pytest

from input.input_errors import VideoInputError
from input.source_folders import (
    SourceFolderError,
    local_folder_name,
    registry_path,
    remote_folder_name,
)


def test_youtube_video_uses_its_id_without_touching_the_registry(tmp_path):
    assert remote_folder_name(tmp_path, "youtube", "dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert not registry_path(tmp_path).exists()


def test_youtube_id_is_kept_exactly_even_with_leading_dash_or_underscore(tmp_path):
    assert remote_folder_name(tmp_path, "youtube", "-abcdefghij") == "-abcdefghij"
    assert remote_folder_name(tmp_path, "youtube", "_abcdefghi_") == "_abcdefghi_"


def test_other_videos_get_sequential_numbers_from_one(tmp_path):
    assert local_folder_name(tmp_path, Path("a/talk.mp4"), 1000) == "1"
    assert local_folder_name(tmp_path, Path("b/other.mp4"), 2000) == "2"
    assert local_folder_name(tmp_path, Path("c/third.mkv"), 3000) == "3"


def test_same_file_keeps_its_number_even_if_moved_or_run_again(tmp_path):
    first = local_folder_name(tmp_path, Path("a/talk.mp4"), 1000)
    local_folder_name(tmp_path, Path("a/other.mp4"), 2000)
    assert local_folder_name(tmp_path, Path("elsewhere/TALK.mp4"), 1000) == first


def test_same_name_but_different_size_is_a_different_video(tmp_path):
    assert local_folder_name(tmp_path, Path("talk.mp4"), 1000) != local_folder_name(tmp_path, Path("talk.mp4"), 2000)


def test_non_youtube_remote_video_is_numbered(tmp_path):
    assert remote_folder_name(tmp_path, "vimeo", "12345") == "1"
    assert remote_folder_name(tmp_path, "vimeo", "12345") == "1"
    assert remote_folder_name(tmp_path, "vimeo", "99999") == "2"


def test_numbers_survive_in_the_registry_file(tmp_path):
    local_folder_name(tmp_path, Path("talk.mp4"), 1000)
    data = json.loads(registry_path(tmp_path).read_text(encoding="utf-8"))
    assert [v["folder"] for v in data["videos"].values()] == ["1"]


def test_lost_registry_does_not_reuse_a_number_already_on_disk(tmp_path):
    (tmp_path / "candidates" / "1").mkdir(parents=True)
    (tmp_path / "source_videos" / "2").mkdir(parents=True)
    assert local_folder_name(tmp_path, Path("new.mp4"), 5) == "3"


def test_corrupt_registry_is_replaced_not_fatal(tmp_path):
    registry_path(tmp_path).write_text("{not json", encoding="utf-8")
    assert local_folder_name(tmp_path, Path("talk.mp4"), 1000) == "1"


def test_unwritable_registry_raises_a_clear_error(tmp_path):
    blocker = tmp_path / "data"
    blocker.write_text("a file, not a folder", encoding="utf-8")
    with pytest.raises(SourceFolderError):
        local_folder_name(blocker, Path("talk.mp4"), 1000)
    assert issubclass(SourceFolderError, VideoInputError)
