"""Tests for output/file_manager.py, metadata_generator.py and the Stage 11 batch behaviour."""

from pathlib import Path

import pytest

import pipeline_steps
from analysis.clip_models import SCORE_COMPONENTS, ClipCandidate
from analysis.clip_scorer import ScoredClip
from config import AppConfig
from input.video_probe import VideoInfo
from optimization.refined_clip import RefinedClip
from output.csv_manager import ClipDatabase, csv_path_for
from output.file_manager import (
    export_clip,
    export_filename,
    is_already_exported,
    remove_temp_files,
    unique_path,
)
from output.metadata_generator import build_metadata, write_metadata
from output.output_errors import FileExportError
from processing.processing_errors import SubtitleError
from processing.video_cutter import CutResult


def make_item(title="Escaping 6 Stars: The Impossible Bunker?", rank=1, start=100.0, end=160.0):
    scores = {name: 60.0 for name in SCORE_COMPONENTS}
    candidate = ClipCandidate(start=start, end=end, title=title, reason="A big reveal.", scores=scores, category="Funny Moment")
    return ScoredClip(clip=RefinedClip(candidate=candidate, start=start, end=end), score=80.0, rank=rank)


def make_config(tmp_path):
    config = AppConfig()
    config.paths.temp_dir = str(tmp_path / "temp")
    config.paths.data_dir = str(tmp_path / "data")
    config.paths.output_dir = str(tmp_path / "output")
    return config


def info(path):
    return VideoInfo(
        path=Path(path), duration_seconds=600.0, width=1920, height=1080, fps=30.0,
        video_codec="h264", audio_codec="aac", rotation=0, size_bytes=1,
    )


# ----- file_manager ------------------------------------------------------

def test_export_filename_is_windows_safe():
    name = export_filename(1, 'Escaping 6 Stars: The "Impossible" Bunker?')
    assert name == "01_Escaping_6_Stars_The_Impossible_Bunker.mp4"
    assert all(ch not in name for ch in ':?"*<>|/\\')
    assert export_filename(2, "???") == "02_source.mp4"


def test_export_copies_and_keeps_the_original(tmp_path):
    source = tmp_path / "temp.mp4"
    source.write_bytes(b"video-bytes")
    final = export_clip(source, tmp_path / "out" / "vid", "01_a.mp4")
    assert final.read_bytes() == b"video-bytes" and source.exists()
    assert not list((tmp_path / "out" / "vid").glob("*.part"))


def test_existing_file_is_never_overwritten_by_default(tmp_path):
    source = tmp_path / "new.mp4"
    source.write_bytes(b"NEW")
    out = tmp_path / "out"
    out.mkdir()
    (out / "01_a.mp4").write_bytes(b"OLD")
    final = export_clip(source, out, "01_a.mp4")
    assert final.name == "01_a_2.mp4"
    assert (out / "01_a.mp4").read_bytes() == b"OLD" and final.read_bytes() == b"NEW"


def test_overwrite_replaces_the_existing_file(tmp_path):
    source = tmp_path / "new.mp4"
    source.write_bytes(b"NEW")
    out = tmp_path / "out"
    out.mkdir()
    (out / "01_a.mp4").write_bytes(b"OLD")
    assert export_clip(source, out, "01_a.mp4", overwrite=True) == out / "01_a.mp4"
    assert (out / "01_a.mp4").read_bytes() == b"NEW"


def test_missing_rendered_file_raises(tmp_path):
    with pytest.raises(FileExportError):
        export_clip(tmp_path / "nope.mp4", tmp_path / "out", "a.mp4")


def test_unique_path_counts_up(tmp_path):
    (tmp_path / "a.mp4").write_text("x")
    (tmp_path / "a_2.mp4").write_text("x")
    assert unique_path(tmp_path / "a.mp4").name == "a_3.mp4"


def test_remove_temp_files_deletes_video_and_ass(tmp_path):
    video = tmp_path / "c.mp4"
    video.write_text("v")
    (tmp_path / "c.ass").write_text("s")
    assert len(remove_temp_files(video)) == 2
    assert not video.exists() and not (tmp_path / "c.ass").exists()
    assert remove_temp_files(video) == []  # nothing left, no error


def test_is_already_exported_needs_status_and_file(tmp_path):
    f = tmp_path / "a.mp4"
    row = {"export_status": "exported", "output_path": str(f)}
    assert not is_already_exported(row)  # file missing
    f.write_text("x")
    assert is_already_exported(row)
    assert not is_already_exported({**row, "export_status": "failed"})
    assert not is_already_exported(None)


# ----- metadata ----------------------------------------------------------

def test_metadata_fields_and_title_limit(tmp_path):
    data = build_metadata(make_item(title="x" * 300))
    assert len(data["title"]) == 100 and data["hashtags"] == ["#shorts", "#funnymoment"]
    path = write_metadata(tmp_path / "m.txt", make_item())
    assert "Title: Escaping 6 Stars" in path.read_text(encoding="utf-8")


# ----- batch behaviour ---------------------------------------------------

def patch_rendering(monkeypatch, calls, fail_ranks=()):
    def fake_create(segments, start, end, output, subtitles, width, height):
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text("ass")

        class _File:
            path = Path(output)

        return _File()

    def fake_render(source, start, end, output, cfg, source_info=None, progress=None, **kwargs):
        rank_name = Path(output).name
        calls.append(rank_name)
        if any(rank_name.startswith(f"rank{r:02d}") for r in fail_ranks):
            raise SubtitleError("no text in range")
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"video")
        return CutResult(Path(output), start, end, end - start, end - start, True, 5, 1080, 1920)

    monkeypatch.setattr(pipeline_steps, "create_subtitle_file", fake_create)
    monkeypatch.setattr(pipeline_steps, "render_vertical_clip", fake_render)


class _Transcript:
    segments = []


def run(config, items, tmp_path, **kwargs):
    video = tmp_path / "talk.mp4"
    return pipeline_steps.run_subtitled(config, items, _Transcript(), video, info(video), "vid", **kwargs)


def test_export_copies_to_output_folder_and_cleans_temp(tmp_path, monkeypatch):
    calls = []
    patch_rendering(monkeypatch, calls)
    config = make_config(tmp_path)
    assert run(config, [make_item()], tmp_path, metadata=True) == 0
    final = tmp_path / "output" / "vid" / "01_Escaping_6_Stars_The_Impossible_Bunker.mp4"
    assert final.is_file() and final.with_suffix(".txt").is_file()
    assert not (tmp_path / "temp" / "subtitled" / "vid").exists()  # temp files and the empty folder are gone
    row = ClipDatabase(csv_path_for(tmp_path / "output")).read_rows()[0]
    assert row["export_status"] == "exported" and row["output_path"] == str(final)


def test_cleanup_can_be_turned_off(tmp_path, monkeypatch):
    patch_rendering(monkeypatch, [])
    config = make_config(tmp_path)
    config.paths.cleanup_temp = False
    run(config, [make_item()], tmp_path)
    assert (tmp_path / "temp" / "subtitled" / "vid" / "rank01_0100-0160.mp4").is_file()


def test_no_export_leaves_clip_in_temp(tmp_path, monkeypatch):
    patch_rendering(monkeypatch, [])
    config = make_config(tmp_path)
    run(config, [make_item()], tmp_path, export=False)
    assert not (tmp_path / "output" / "vid").exists()
    assert (tmp_path / "temp" / "subtitled" / "vid" / "rank01_0100-0160.mp4").is_file()


def test_second_run_skips_clips_that_are_already_exported(tmp_path, monkeypatch):
    calls = []
    patch_rendering(monkeypatch, calls)
    config = make_config(tmp_path)
    run(config, [make_item()], tmp_path)
    assert run(config, [make_item()], tmp_path) == 0
    assert len(calls) == 1  # rendered once only
    assert len(list((tmp_path / "output" / "vid").glob("*.mp4"))) == 1


def test_overwrite_rerenders_and_replaces(tmp_path, monkeypatch):
    calls = []
    patch_rendering(monkeypatch, calls)
    config = make_config(tmp_path)
    run(config, [make_item()], tmp_path)
    run(config, [make_item()], tmp_path, overwrite=True)
    assert len(calls) == 2
    assert len(list((tmp_path / "output" / "vid").glob("*.mp4"))) == 1


def test_exported_clip_deleted_by_user_is_rendered_again(tmp_path, monkeypatch):
    calls = []
    patch_rendering(monkeypatch, calls)
    config = make_config(tmp_path)
    run(config, [make_item()], tmp_path)
    next((tmp_path / "output" / "vid").glob("*.mp4")).unlink()
    run(config, [make_item()], tmp_path)
    assert len(calls) == 2


def test_failed_clip_is_retried_and_others_still_export(tmp_path, monkeypatch):
    calls = []
    patch_rendering(monkeypatch, calls, fail_ranks=(2,))
    config = make_config(tmp_path)
    items = [make_item(rank=1, start=100, end=160), make_item(title="Second", rank=2, start=300, end=360)]
    assert run(config, items, tmp_path) == 7
    rows = {r["rank"]: r["export_status"] for r in ClipDatabase(csv_path_for(tmp_path / "output")).read_rows()}
    assert rows == {"1": "exported", "2": "failed"}
    patch_rendering(monkeypatch, calls)  # the problem is fixed
    assert run(config, items, tmp_path) == 0
    rows = {r["rank"]: r["export_status"] for r in ClipDatabase(csv_path_for(tmp_path / "output")).read_rows()}
    assert rows == {"1": "exported", "2": "exported"}
    assert len(calls) == 3  # first run: ranks 1 and 2; second run: only rank 2 again


def test_existing_output_file_is_not_rendered_again_even_without_a_database_row(tmp_path, monkeypatch):
    calls = []
    patch_rendering(monkeypatch, calls)
    config = make_config(tmp_path)
    final = tmp_path / "output" / "vid" / "01_Escaping_6_Stars_The_Impossible_Bunker.mp4"
    final.parent.mkdir(parents=True)
    final.write_bytes(b"already here")
    stale = tmp_path / "temp" / "subtitled" / "vid" / "rank01_0100-0160.mp4"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old temp")
    assert run(config, [make_item()], tmp_path) == 0
    assert calls == []  # no rendering at all
    assert final.read_bytes() == b"already here"
    assert not stale.exists()  # leftover temp file removed to save space
    row = ClipDatabase(csv_path_for(tmp_path / "output")).read_rows()[0]
    assert row["export_status"] == "exported" and row["output_path"] == str(final)


def test_skip_leaves_temp_files_alone_when_cleanup_is_off(tmp_path, monkeypatch):
    patch_rendering(monkeypatch, [])
    config = make_config(tmp_path)
    config.paths.cleanup_temp = False
    final = tmp_path / "output" / "vid" / "01_Escaping_6_Stars_The_Impossible_Bunker.mp4"
    final.parent.mkdir(parents=True)
    final.write_bytes(b"x")
    stale = tmp_path / "temp" / "subtitled" / "vid" / "rank01_0100-0160.mp4"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    run(config, [make_item()], tmp_path)
    assert stale.exists()
