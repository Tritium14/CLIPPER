"""Tests for processing/output_layout.py and the per-video folders used by the render steps."""

from pathlib import Path

import pipeline_steps
from analysis.clip_models import SCORE_COMPONENTS, ClipCandidate
from analysis.clip_scorer import ScoredClip
from config import AppConfig
from input.video_probe import VideoInfo
from optimization.refined_clip import RefinedClip
from processing.output_layout import data_dir_for, migrate_legacy_data, render_dir
from processing.video_cutter import CutResult, cut_filename


def _config(tmp_path):
    config = AppConfig()
    config.paths.temp_dir = str(tmp_path / "temp")
    config.paths.data_dir = str(tmp_path / "data")
    # Stage 10 writes the clip database into output_dir; keep it out of the real project folder.
    config.paths.output_dir = str(tmp_path / "output")
    return config


def test_render_dir_is_temp_kind_then_video(tmp_path):
    assert render_dir(_config(tmp_path), "vertical", "abc") == tmp_path / "temp" / "vertical" / "abc"


def test_data_dir_for_is_data_kind_then_video(tmp_path):
    config = _config(tmp_path)
    assert data_dir_for(config, "source_videos", "dQw4w9WgXcQ") == tmp_path / "data" / "source_videos" / "dQw4w9WgXcQ"
    assert data_dir_for(config, "candidates", "2") == tmp_path / "data" / "candidates" / "2"


def test_clip_file_names_have_no_source_prefix():
    assert cut_filename("", 1, 125.2, 309.6) == "rank01_0125-0310.mp4"
    assert cut_filename("vid", 1, 125.2, 309.6) == "vid_rank01_0125-0310.mp4"


def _selected():
    scores = {name: 60.0 for name in SCORE_COMPONENTS}
    candidate = ClipCandidate(start=100, end=160, title="T", reason="", scores=scores)
    refined = RefinedClip(candidate=candidate, start=100.0, end=160.0)
    return [ScoredClip(clip=refined, score=80.0, rank=1)]


def _info(path):
    return VideoInfo(
        path=Path(path), duration_seconds=600.0, width=1920, height=1080, fps=30.0,
        video_codec="h264", audio_codec="aac", rotation=0, size_bytes=4242,
    )


def _fake_render(seen):
    def fake(source, start, end, output, cfg, source_info=None, progress=None, **kwargs):
        seen.append((Path(output), kwargs))
        return CutResult(Path(output), start, end, end - start, end - start, True, 1000, 0, 0)

    return fake


def test_cut_and_vertical_write_into_per_video_folders(tmp_path, monkeypatch):
    config = _config(tmp_path)
    seen = []
    monkeypatch.setattr(pipeline_steps, "cut_clip", _fake_render(seen))
    monkeypatch.setattr(pipeline_steps, "render_vertical_clip", _fake_render(seen))
    video = tmp_path / "talk.mp4"
    info = _info(video)

    assert pipeline_steps.run_cutting(config, _selected(), video, info, "dQw4w9WgXcQ") == 0
    assert pipeline_steps.run_vertical(config, _selected(), video, info, "dQw4w9WgXcQ") == 0
    assert seen[0][0] == tmp_path / "temp" / "cuts" / "dQw4w9WgXcQ" / "rank01_0100-0160.mp4"
    assert seen[1][0] == tmp_path / "temp" / "vertical" / "dQw4w9WgXcQ" / "rank01_0100-0160.mp4"

    seen.clear()
    pipeline_steps.run_vertical(config, _selected(), video, info, "3")  # a numbered (non-YouTube) video
    assert seen[0][0] == tmp_path / "temp" / "vertical" / "3" / "rank01_0100-0160.mp4"


def test_subtitle_file_is_written_next_to_its_video(tmp_path, monkeypatch):
    config = _config(tmp_path)
    seen = []
    written = []

    def fake_create(segments, start, end, output, subtitles, width, height):
        written.append(Path(output))

        class _File:
            path = Path(output)

        return _File()

    monkeypatch.setattr(pipeline_steps, "create_subtitle_file", fake_create)
    monkeypatch.setattr(pipeline_steps, "render_vertical_clip", _fake_render(seen))
    video = tmp_path / "talk.mp4"

    class _Transcript:
        segments = []

    code = pipeline_steps.run_subtitled(config, _selected(), _Transcript(), video, _info(video), "dQw4w9WgXcQ", export=False)
    assert code == 0
    folder = tmp_path / "temp" / "subtitled" / "dQw4w9WgXcQ"
    assert seen[0][0] == folder / "rank01_0100-0160.mp4"
    assert written == [folder / "rank01_0100-0160.ass"]  # same folder, same name as the video
    assert seen[0][1]["subtitle_file"] == folder / "rank01_0100-0160.ass"
    assert not (tmp_path / "temp" / "subtitles").exists()  # no separate subtitle directory any more


def test_saved_data_goes_into_the_video_folder(tmp_path):
    from analysis.candidate_store import candidate_file_path, save_candidates

    config = _config(tmp_path)
    path = candidate_file_path(config.paths.data_dir_path, "dQw4w9WgXcQ")
    save_candidates(path, [], "T")
    assert path == tmp_path / "data" / "candidates" / "dQw4w9WgXcQ" / "candidates.json"
    assert path.is_file()


def test_old_flat_json_files_move_into_the_video_folder(tmp_path):
    config = _config(tmp_path)
    old_dir = tmp_path / "data" / "candidates"
    old_dir.mkdir(parents=True)
    for suffix in ("candidates", "refined", "selected"):
        (old_dir / f"youtube_dQw4w9WgXcQ_{suffix}.json").write_text("{}", encoding="utf-8")

    moved = migrate_legacy_data(config, "youtube_dQw4w9WgXcQ", "dQw4w9WgXcQ")
    new_dir = old_dir / "dQw4w9WgXcQ"
    assert sorted(p.name for p in moved) == ["candidates.json", "refined.json", "selected.json"]
    assert sorted(p.name for p in new_dir.iterdir()) == ["candidates.json", "refined.json", "selected.json"]
    assert not list(old_dir.glob("*.json"))


def test_migration_never_overwrites_newer_files(tmp_path):
    config = _config(tmp_path)
    old_dir = tmp_path / "data" / "candidates"
    (old_dir / "7").mkdir(parents=True)
    (old_dir / "talk_candidates.json").write_text("old", encoding="utf-8")
    (old_dir / "7" / "candidates.json").write_text("new", encoding="utf-8")

    assert migrate_legacy_data(config, "talk", "7") == []
    assert (old_dir / "7" / "candidates.json").read_text(encoding="utf-8") == "new"
    assert (old_dir / "talk_candidates.json").exists()


def test_clip_database_is_written_to_the_configured_output_dir(tmp_path, monkeypatch):
    config = _config(tmp_path)
    monkeypatch.setattr(pipeline_steps, "cut_clip", _fake_render([]))
    video = tmp_path / "talk.mp4"
    assert pipeline_steps.run_cutting(config, _selected(), video, _info(video), "abc") == 0
    assert (tmp_path / "output" / "clips_database.csv").is_file()
