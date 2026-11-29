"""Tests for analysis/clip_selector.py, selection_store.py, and selection_report.py."""

import pytest

from analysis.analysis_errors import CandidateStoreError
from analysis.clip_models import SCORE_COMPONENTS, ClipCandidate
from analysis.clip_scorer import score_clips
from analysis.clip_selector import select_clips
from analysis.selection_report import format_overlap_decisions, format_ranking
from analysis.selection_store import load_selection, save_selection, selection_file_path
from config import ConfigError, ScoringWeights, SelectionConfig
from optimization.overlap_optimizer import OverlapDecision
from optimization.refined_clip import RefinedClip


def scored(*values):
    clips = []
    for index, value in enumerate(values):
        start = index * 100.0
        scores = {name: float(value) for name in SCORE_COMPONENTS}
        candidate = ClipCandidate(start=start, end=start + 60.0, title=f"Clip {value}", reason="", scores=scores)
        clips.append(RefinedClip(candidate=candidate, start=start, end=start + 60.0))
    return score_clips(clips, ScoringWeights())


def test_threshold_and_limit():
    result = select_clips(scored(90, 70, 55, 40), SelectionConfig(num_clips=2, min_score=60))
    assert [s.score for s in result.selected] == [90.0, 70.0]
    assert [s.score for s in result.below_min_score] == [55.0, 40.0]
    assert result.over_limit == []


def test_limit_leaves_out_good_clips():
    result = select_clips(scored(90, 70, 55), SelectionConfig(num_clips=1, min_score=60))
    assert [s.score for s in result.selected] == [90.0]
    assert [s.score for s in result.over_limit] == [70.0]


def test_weak_clips_never_fill_the_quota():
    result = select_clips(scored(90, 30, 20), SelectionConfig(num_clips=5, min_score=60))
    assert len(result.selected) == 1


def test_ranks_are_renumbered_from_one():
    result = select_clips(scored(40, 90, 70), SelectionConfig(num_clips=2, min_score=50))
    assert [s.rank for s in result.selected] == [1, 2]
    assert [s.score for s in result.selected] == [90.0, 70.0]


def test_nothing_selected_when_all_below_minimum():
    result = select_clips(scored(30, 20), SelectionConfig(num_clips=3, min_score=60))
    assert result.selected == []


def test_merge_margin_validation():
    SelectionConfig().validate()
    with pytest.raises(ConfigError):
        SelectionConfig(merge_score_margin=150).validate()


def test_store_round_trip(tmp_path):
    path = tmp_path / "deep" / "sel.json"
    original = select_clips(scored(90, 70), SelectionConfig()).selected
    save_selection(path, original, "My Video")
    loaded, metadata = load_selection(path)
    assert loaded == original
    assert metadata["source"] == "My Video"


def test_store_errors(tmp_path):
    with pytest.raises(CandidateStoreError):
        load_selection(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text('{"selected": [{"score": 1}]}', encoding="utf-8")
    with pytest.raises(CandidateStoreError):
        load_selection(bad)
    broken = tmp_path / "broken.json"
    broken.write_text("{oops", encoding="utf-8")
    with pytest.raises(CandidateStoreError):
        load_selection(broken)


def test_file_path(tmp_path):
    assert selection_file_path(tmp_path, "dQw4w9WgXcQ") == tmp_path / "candidates" / "dQw4w9WgXcQ" / "selected.json"


def test_reports():
    table = format_ranking(select_clips(scored(90, 70), SelectionConfig()).selected)
    lines = table.splitlines()
    assert "Clip 90" in lines[1] and "90.0" in lines[1]
    assert "Clip 70" in lines[2]

    text = format_overlap_decisions(
        [
            OverlapDecision("removed", 0.6, "0:01:40-0:02:30", "0:02:00-0:02:50", "lower score"),
            OverlapDecision("merged", 0.7, "0:01:40-0:03:00", "0:02:00-0:03:00", "close scores"),
        ]
    )
    assert "removed" in text and "merged" in text and "60%" in text