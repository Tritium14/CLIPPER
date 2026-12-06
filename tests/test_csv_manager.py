"""Tests for output/csv_manager.py, clip_record_builder.py, and csv_report.py."""

import csv

import pytest

from analysis.clip_models import SCORE_COMPONENTS, ClipCandidate
from analysis.clip_scorer import score_clips
from config import ScoringWeights
from output.clip_record_builder import build_record, clip_id_for
from output.csv_manager import (
    CSV_COLUMNS,
    STATUS_EXPORTED,
    STATUS_FAILED,
    STATUS_PROCESSING,
    ClipDatabase,
    ClipRecord,
    clean_error,
    csv_path_for,
)
from output.csv_report import format_database_table
from output.output_errors import CsvDatabaseError
from optimization.refined_clip import RefinedClip


def make_scored(start=125.0, end=310.4, value=80.0):
    scores = {name: value for name in SCORE_COMPONENTS}
    candidate = ClipCandidate(start=start - 3, end=end - 2, title="A, \"quoted\" title", reason="", scores=scores)
    return score_clips([RefinedClip(candidate=candidate, start=start, end=end)], ScoringWeights())[0]


def record(clip_id="vid_vertical_00125-00310", **kwargs):
    return ClipRecord(clip_id=clip_id, title="Title", **kwargs)


def test_csv_path_is_next_to_exports(tmp_path):
    assert csv_path_for(tmp_path / "out") == tmp_path / "out" / "clips_database.csv"


def test_first_write_creates_file_with_header(tmp_path):
    db = ClipDatabase(tmp_path / "sub" / "db.csv")
    db.upsert(record())
    with open(db.path, newline="", encoding="utf-8-sig") as handle:
        assert next(csv.reader(handle)) == list(CSV_COLUMNS)
    assert len(db.read_rows()) == 1


def test_new_ids_are_appended_in_order(tmp_path):
    db = ClipDatabase(tmp_path / "db.csv")
    for name in ("a", "b", "c"):
        db.upsert(record(clip_id=name))
    assert [row["clip_id"] for row in db.read_rows()] == ["a", "b", "c"]


def test_same_id_updates_instead_of_duplicating(tmp_path):
    db = ClipDatabase(tmp_path / "db.csv")
    db.upsert(record(export_status=STATUS_PROCESSING))
    first = db.get("vid_vertical_00125-00310")
    db.upsert(record(export_status=STATUS_EXPORTED, actual_duration=185.2))
    rows = db.read_rows()
    assert len(rows) == 1
    assert rows[0]["export_status"] == STATUS_EXPORTED
    assert rows[0]["actual_duration"] == "185.20"
    assert rows[0]["created_at"] == first["created_at"]


def test_update_status_records_failure_and_error(tmp_path):
    db = ClipDatabase(tmp_path / "db.csv")
    db.upsert(record())
    db.update_status("vid_vertical_00125-00310", STATUS_FAILED, "FFmpeg\nfailed:  bad\tinput")
    row = db.get("vid_vertical_00125-00310")
    assert row["export_status"] == STATUS_FAILED
    assert row["error_message"] == "FFmpeg failed: bad input"


def test_update_status_unknown_clip_raises(tmp_path):
    db = ClipDatabase(tmp_path / "db.csv")
    with pytest.raises(CsvDatabaseError):
        db.update_status("missing", STATUS_FAILED)


def test_empty_clip_id_rejected(tmp_path):
    with pytest.raises(CsvDatabaseError):
        ClipDatabase(tmp_path / "db.csv").upsert(record(clip_id="  "))


def test_missing_file_reads_as_empty(tmp_path):
    assert ClipDatabase(tmp_path / "none.csv").read_rows() == []


def test_old_column_layout_is_upgraded_and_values_kept(tmp_path):
    path = tmp_path / "db.csv"
    path.write_text("clip_id,title,export_status\nold1,Old title,exported\n", encoding="utf-8")
    db = ClipDatabase(path)
    db.upsert(record(clip_id="new1"))
    rows = db.read_rows()
    assert [r["clip_id"] for r in rows] == ["old1", "new1"]
    assert rows[0]["title"] == "Old title" and rows[0]["export_status"] == "exported"
    with open(path, newline="", encoding="utf-8-sig") as handle:
        assert next(csv.reader(handle)) == list(CSV_COLUMNS)


def test_commas_quotes_and_newlines_survive(tmp_path):
    db = ClipDatabase(tmp_path / "db.csv")
    db.upsert(ClipRecord(clip_id="x", title='He said "hi", then\nleft'))
    assert db.get("x")["title"] == 'He said "hi", then\nleft'


def test_error_text_is_flattened_and_limited():
    assert clean_error("a\n b\t c") == "a b c"
    assert len(clean_error("x" * 2000)) == 500


def test_data_is_on_disk_after_each_write(tmp_path):
    # A second database object (like a restarted program) sees every earlier write.
    path = tmp_path / "db.csv"
    ClipDatabase(path).upsert(record(clip_id="a", export_status=STATUS_PROCESSING))
    assert ClipDatabase(path).get("a")["export_status"] == STATUS_PROCESSING


def test_locked_file_gives_clear_error(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    db = ClipDatabase(blocker / "db.csv")  # parent is a file, so it can never be created
    with pytest.raises(CsvDatabaseError) as info:
        db.upsert(record())
    assert "Excel" in str(info.value)


def test_clip_id_uses_times_not_rank():
    assert clip_id_for("dQw4w9WgXcQ", "subtitled", 125.0, 310.4) == "dQw4w9WgXcQ_subtitled_00125-00310"
    assert clip_id_for("1", "cut", 5.9, 20.5) == "1_cut_00005-00020"


def test_build_record_has_times_score_and_components(tmp_path):
    item = make_scored()
    rec = build_record(item, "vid", "My Video", "https://youtu.be/x", "vertical", tmp_path / "rank01.mp4")
    row = rec.to_row()
    assert row["final_start"] == "125.00" and row["final_end"] == "310.40"
    assert row["original_start"] == "122.00" and row["original_end"] == "308.40"
    assert row["duration"] == "185.40"
    assert row["overall_score"] == "80.00"
    assert all(row[f"score_{name}"] == "80.00" for name in SCORE_COMPONENTS)
    assert row["output_filename"] == "rank01.mp4"
    assert row["source_url"] == "https://youtu.be/x"
    assert row["export_status"] == STATUS_PROCESSING
    assert set(row) == set(CSV_COLUMNS) - set()


def test_report_table_and_counts(tmp_path):
    db = ClipDatabase(tmp_path / "db.csv")
    db.upsert(record(clip_id="a", export_status=STATUS_EXPORTED))
    db.upsert(record(clip_id="b", export_status=STATUS_FAILED, error_message="boom"))
    text = format_database_table(db.read_rows())
    assert "boom" in text and "1 exported" in text and "1 failed" in text
    assert format_database_table([]) == "The clip database is empty."
