"""Tests for optimization/clip_boundary_optimizer.py."""

import pytest

from analysis.clip_models import SCORE_COMPONENTS, ClipCandidate
from config import AppConfig, BoundaryConfig, ConfigError
from input.transcript_models import Transcript, TranscriptSegment
from optimization.clip_boundary_optimizer import optimize_boundaries
from optimization.duration_validator import check_duration


def make_transcript(count=60, texts=None):
    """Segments of 9 s every 10 s ('Sentence i.'), so there is a 1 s gap between them."""
    texts = texts or {}
    segments = [
        TranscriptSegment(i * 10.0, i * 10.0 + 9.0, texts.get(i, f"Sentence {i}."))
        for i in range(count)
    ]
    return Transcript(segments, "text")


def cand(start, end, interest=80.0):
    scores = {name: 60.0 for name in SCORE_COMPONENTS}
    scores["interestingness"] = interest
    return ClipCandidate(start=start, end=end, title="Clip", reason="", scores=scores)


def run(candidates, transcript, config=None):
    return optimize_boundaries(candidates, transcript, config or AppConfig())


def only(result):
    assert len(result.clips) == 1, result.rejected
    return result.clips[0]


def test_clean_candidate_gets_padding_only():
    clip = only(run([cand(100, 150)], make_transcript()))
    assert clip.start == pytest.approx(99.8)
    assert clip.end == pytest.approx(149.4)
    assert clip.start_on_boundary and clip.end_on_boundary
    assert clip.original_start == 100 and clip.original_end == 150


def test_start_moves_back_to_sentence_start():
    transcript = make_transcript(texts={9: "Sentence 9 and"})  # no period: sentence runs on
    clip = only(run([cand(103, 150)], transcript))
    assert clip.start == pytest.approx(89.8)
    assert clip.start_on_boundary
    assert any("start moved" in note and "earlier" in note for note in clip.adjustments)


def test_end_extends_to_sentence_end():
    transcript = make_transcript(texts={14: "Sentence 14 and"})
    clip = only(run([cand(100, 145)], transcript))
    assert clip.end == pytest.approx(159.4)
    assert clip.end_on_boundary
    assert any("end moved" in note and "later" in note for note in clip.adjustments)


def test_long_candidate_is_shortened_at_a_sentence_end():
    clip = only(run([cand(100, 320)], make_transcript()))
    assert clip.duration <= 180.0
    assert clip.end == pytest.approx(279.4)
    assert clip.start == pytest.approx(99.8)
    assert clip.end_on_boundary
    assert any("shortened" in note for note in clip.adjustments)


def test_candidate_that_cannot_be_shortened_is_rejected():
    result = run([cand(100, 500)], make_transcript())
    assert result.clips == []
    assert len(result.rejected) == 1
    assert "shortened" in result.rejected[0].reason


def test_over_preferred_is_kept_when_within_absolute_maximum():
    config = AppConfig()
    config.boundaries.min_retained_fraction = 0.9
    transcript = Transcript(
        [TranscriptSegment(0.0, 95.0, "Long one."), TranscriptSegment(100.0, 190.0, "Long two.")],
        "text",
    )
    clip = only(run([cand(0.5, 190)], transcript, config))
    assert 180.0 < clip.duration <= 200.0
    assert any("preferred" in note for note in clip.adjustments)
    assert check_duration(clip.start, clip.end, config.durations).is_exportable


def test_short_candidate_is_extended_to_minimum():
    clip = only(run([cand(100, 110)], make_transcript()))
    assert clip.duration >= 20.0
    assert clip.end == pytest.approx(129.4)
    assert any("minimum" in note for note in clip.adjustments)


def test_too_short_transcript_is_rejected():
    result = run([cand(0, 19)], make_transcript(count=2))
    assert result.clips == []
    assert "minimum" in result.rejected[0].reason


def test_leading_filler_is_removed():
    transcript = make_transcript(texts={10: "So yeah."})
    clip = only(run([cand(100, 150)], transcript))
    assert clip.start == pytest.approx(109.8)
    assert any("filler" in note for note in clip.adjustments)


def test_filler_trimming_can_be_disabled():
    config = AppConfig()
    config.boundaries.trim_filler = False
    transcript = make_transcript(texts={10: "So yeah."})
    clip = only(run([cand(100, 150)], transcript, config))
    assert clip.start == pytest.approx(99.8)


def test_candidate_outside_transcript_is_rejected():
    result = run([cand(900, 960)], make_transcript(count=10))
    assert result.clips == []
    assert "outside" in result.rejected[0].reason


def test_results_are_sorted_by_start_time():
    result = run([cand(300, 350), cand(100, 150)], make_transcript())
    assert [clip.original_start for clip in result.clips] == [100, 300]


def test_every_clip_respects_the_duration_limits():
    config = AppConfig()
    candidates = [cand(10 + i * 40, 10 + i * 40 + d) for i, d in enumerate((15, 60, 120, 175, 210))]
    result = run(candidates, make_transcript(count=80), config)
    assert result.clips
    for clip in result.clips:
        assert check_duration(clip.start, clip.end, config.durations).is_exportable


def test_unpunctuated_transcript_without_pauses_uses_caption_edges():
    segments = [TranscriptSegment(i * 10.0, i * 10.0 + 10.0, f"word {i} here") for i in range(20)]
    result = run([cand(55, 125)], Transcript(segments, "text"))
    clip = only(result)
    assert any("caption edges" in warning for warning in result.warnings)
    assert clip.start == pytest.approx(50.0)
    assert clip.end == pytest.approx(130.0)


def test_pauses_are_used_when_there_is_no_punctuation():
    segments = []
    for i in range(20):
        start = i * 10.0 + (2.0 if i >= 5 else 0.0)  # one 2 s pause before segment 5
        segments.append(TranscriptSegment(start, start + 10.0, f"word {i} here"))
    result = run([cand(55, 120), cand(75, 130)], Transcript(segments, "text"))
    assert result.warnings == []
    first, second = result.clips
    assert first.start == pytest.approx(51.8)
    assert first.start_on_boundary and not first.end_on_boundary
    assert not second.start_on_boundary and not second.end_on_boundary
    assert any("could not be aligned" in note for note in second.adjustments)


def test_boundary_config_validation():
    BoundaryConfig().validate()
    with pytest.raises(ConfigError):
        BoundaryConfig(max_backtrack_seconds=-1).validate()
    with pytest.raises(ConfigError):
        BoundaryConfig(min_retained_fraction=0.0).validate()
    with pytest.raises(ConfigError):
        BoundaryConfig(lead_in_padding_seconds=5).validate()
    AppConfig().validate()