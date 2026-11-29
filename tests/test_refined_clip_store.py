"""Tests for optimization/refined_clip_store.py and boundary_report.py."""

import pytest

from analysis.clip_models import SCORE_COMPONENTS, ClipCandidate
from optimization.boundary_report import format_refined_table, format_rejected
from optimization.optimization_errors import RefinedClipStoreError
from optimization.refined_clip import RefinedClip, RejectedClip
from optimization.refined_clip_store import load_refined_clips, refined_file_path, save_refined_clips


def make_candidate(start=60.0, end=120.0, title="A title"):
    scores = {name: 50.0 for name in SCORE_COMPONENTS}
    scores["interestingness"] = 75.0
    return ClipCandidate(start=start, end=end, title=title, reason="why", scores=scores)


def make_clip(start=59.8, end=120.4, notes=("end moved 0.4s later",)):
    return RefinedClip(
        candidate=make_candidate(),
        start=start,
        end=end,
        adjustments=tuple(notes),
        start_on_boundary=True,
        end_on_boundary=False,
    )


def test_properties():
    clip = make_clip()
    assert clip.duration == pytest.approx(60.6)
    assert clip.original_start == 60.0
    assert clip.original_end == 120.0
    assert clip.title == "A title"


def test_round_trip(tmp_path):
    path = tmp_path / "sub" / "refined.json"
    original = [make_clip(), make_clip(start=200.0, end=250.0, notes=())]
    save_refined_clips(path, original, "My Video")
    loaded, metadata = load_refined_clips(path)
    assert loaded == original
    assert metadata["source"] == "My Video"


def test_missing_and_malformed_files_raise(tmp_path):
    with pytest.raises(RefinedClipStoreError):
        load_refined_clips(tmp_path / "nope.json")

    bad_json = tmp_path / "a.json"
    bad_json.write_text("{oops", encoding="utf-8")
    with pytest.raises(RefinedClipStoreError):
        load_refined_clips(bad_json)

    bad_shape = tmp_path / "b.json"
    bad_shape.write_text('{"clips": [{"start": 1}]}', encoding="utf-8")
    with pytest.raises(RefinedClipStoreError):
        load_refined_clips(bad_shape)


def test_file_path(tmp_path):
    assert refined_file_path(tmp_path, "dQw4w9WgXcQ") == tmp_path / "candidates" / "dQw4w9WgXcQ" / "refined.json"


def test_reports_show_times_notes_and_reasons():
    table = format_refined_table([make_clip()])
    assert "0:00:59-0:02:00" in table or "0:01:00-0:02:00" in table
    assert "0:01:00-0:02:00" in table
    assert "end moved 0.4s later" in table

    text = format_rejected([RejectedClip(make_candidate(), "too short")])
    assert "too short" in text
    assert "A title" in text