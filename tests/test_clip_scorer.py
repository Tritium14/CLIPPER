"""Tests for analysis/clip_scorer.py."""

import pytest

from analysis.clip_models import SCORE_COMPONENTS, ClipCandidate
from analysis.clip_scorer import ScoredClip, assign_ranks, calculate_score, score_clips
from config import ScoringWeights
from optimization.refined_clip import RefinedClip


def make_clip(start=100.0, end=160.0, hook=50.0, **overrides):
    scores = {name: 50.0 for name in SCORE_COMPONENTS}
    scores["hook_strength"] = hook
    scores.update(overrides)
    candidate = ClipCandidate(start=start, end=end, title="t", reason="", scores=scores)
    return RefinedClip(candidate=candidate, start=start, end=end)


def test_all_components_equal_gives_that_score():
    scores = {name: 80.0 for name in SCORE_COMPONENTS}
    assert calculate_score(scores, ScoringWeights()) == 80.0


def test_default_weights_calculation():
    scores = dict(interestingness=100, hook_strength=0, context_completeness=0,
                  emotional_impact=0, standalone_quality=0, relevance=0)
    assert calculate_score(scores, ScoringWeights()) == pytest.approx(30.0)


def test_weights_are_normalized():
    scores = {name: 0.0 for name in SCORE_COMPONENTS}
    scores["hook_strength"] = 100.0
    only_hook = ScoringWeights(0, 5, 0, 0, 0, 0)
    assert calculate_score(scores, only_hook) == 100.0
    assert calculate_score(scores, ScoringWeights(0, 1, 0, 0, 0, 0)) == 100.0


def test_score_stays_within_0_to_100():
    high = {name: 100.0 for name in SCORE_COMPONENTS}
    low = {name: 0.0 for name in SCORE_COMPONENTS}
    assert calculate_score(high, ScoringWeights()) == 100.0
    assert calculate_score(low, ScoringWeights()) == 0.0


def test_ranking_orders_by_score_then_hook_then_start():
    clips = [
        make_clip(start=300.0, end=360.0, interestingness=60.0),
        make_clip(start=100.0, end=160.0, interestingness=90.0),
        make_clip(start=500.0, end=560.0, interestingness=60.0, hook=70.0),
    ]
    scored = score_clips(clips, ScoringWeights())
    assert [s.clip.start for s in scored] == [100.0, 500.0, 300.0]
    assert [s.rank for s in scored] == [1, 2, 3]


def test_equal_scores_fall_back_to_earlier_start():
    scored = score_clips([make_clip(start=300.0, end=360.0), make_clip(start=100.0, end=160.0)], ScoringWeights())
    assert [s.clip.start for s in scored] == [100.0, 300.0]


def test_scored_clip_round_trip():
    original = score_clips([make_clip()], ScoringWeights())[0]
    assert ScoredClip.from_dict(original.to_dict()) == original


def test_assign_ranks_is_idempotent():
    scored = score_clips([make_clip(interestingness=70.0), make_clip(start=300.0, end=360.0)], ScoringWeights())
    assert assign_ranks(scored) == scored