"""Tests for output/render_tracker.py."""

from analysis.clip_models import SCORE_COMPONENTS, ClipCandidate
from analysis.clip_scorer import score_clips
from config import AppConfig, ScoringWeights
from optimization.refined_clip import RefinedClip
from output.csv_manager import ClipDatabase
from output.output_errors import CsvDatabaseError
from output.render_tracker import RenderTracker


def item():
    scores = {name: 70.0 for name in SCORE_COMPONENTS}
    candidate = ClipCandidate(start=10.0, end=70.0, title="T", reason="", scores=scores)
    return score_clips([RefinedClip(candidate=candidate, start=10.0, end=70.0)], ScoringWeights())[0]


def make_tracker(tmp_path):
    config = AppConfig()
    config.paths.output_dir = str(tmp_path / "out")
    return RenderTracker(config, "vid", "Video", "", "subtitled")


def test_started_then_succeeded(tmp_path):
    tracker = make_tracker(tmp_path)
    clip = item()
    out = tmp_path / "rank01_0010-0070.mp4"
    tracker.started(clip, out)
    assert ClipDatabase(tracker.path).read_rows()[0]["export_status"] == "processing"
    tracker.succeeded(clip, out, 60.1)
    rows = ClipDatabase(tracker.path).read_rows()
    assert len(rows) == 1
    assert rows[0]["export_status"] == "exported" and rows[0]["actual_duration"] == "60.10"


def test_failed_keeps_error(tmp_path):
    tracker = make_tracker(tmp_path)
    clip = item()
    out = tmp_path / "x.mp4"
    tracker.started(clip, out)
    tracker.failed(clip, out, "No transcript text in range")
    row = ClipDatabase(tracker.path).read_rows()[0]
    assert row["export_status"] == "failed" and row["error_message"] == "No transcript text in range"


def test_database_error_never_raises(tmp_path):
    class Broken:
        path = tmp_path / "db.csv"

        def upsert(self, record):
            raise CsvDatabaseError("locked")

    config = AppConfig()
    tracker = RenderTracker(config, "vid", "Video", "", "cut", database=Broken())
    tracker.started(item(), tmp_path / "x.mp4")
    tracker.succeeded(item(), tmp_path / "x.mp4", 1.0)
    assert tracker.write_failures == 2
