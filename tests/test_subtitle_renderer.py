"""Tests for processing/subtitle_renderer.py (Stage 9): timing, phrasing, ASS text, filter escaping."""

import shutil
import subprocess
from pathlib import Path

import pytest

from config import AppConfig, ConfigError, SubtitleConfig
from input.transcript_models import TranscriptSegment
from processing.processing_errors import SubtitleError
from processing.subtitle_renderer import (
    SubtitleCue,
    SubtitleWord,
    ass_color,
    ass_filter_expression,
    build_subtitle_cues,
    correct_words,
    create_subtitle_file,
    escape_ass_text,
    escape_filter_path,
    format_ass_time,
    group_into_cues,
    render_ass_document,
    resolve_cue_overlaps,
    words_for_clip,
)


def seg(start, end, text):
    return TranscriptSegment(start=start, end=end, text=text)


def word(text, start, end):
    return SubtitleWord(text, start, end)


def cue_of(*words):
    return SubtitleCue((tuple(words),))


@pytest.fixture
def style():
    return SubtitleConfig()


# --- timestamp adjustment (required test) ---------------------------------------------------


def test_times_are_relative_to_clip_start():
    groups = words_for_clip([seg(100.0, 104.0, "one two three four")], 100.0, 110.0)
    words = groups[0]
    assert words[0].start == pytest.approx(0.0)
    assert words[-1].end == pytest.approx(4.0)
    assert [w.text for w in words] == ["one", "two", "three", "four"]


def test_times_shift_by_a_non_zero_clip_start():
    groups = words_for_clip([seg(125.0, 127.0, "hello there")], 120.0, 140.0)
    assert groups[0][0].start == pytest.approx(5.0)
    assert groups[0][-1].end == pytest.approx(7.0)


def test_segments_outside_the_clip_are_ignored():
    segments = [seg(0, 5, "before"), seg(12, 14, "inside"), seg(30, 35, "after")]
    groups = words_for_clip(segments, 10.0, 20.0)
    assert [[w.text for w in g] for g in groups] == [["inside"]]


def test_a_segment_overlapping_the_clip_start_keeps_only_the_heard_words():
    # 4 equal-length words over 8 s; the clip starts at 4 s, so only the last two are heard.
    groups = words_for_clip([seg(0.0, 8.0, "aaaa bbbb cccc dddd")], 4.0, 20.0)
    assert [w.text for w in groups[0]] == ["cccc", "dddd"]
    assert groups[0][0].start == pytest.approx(0.0)


def test_a_segment_overlapping_the_clip_end_is_clamped_to_the_clip_length():
    groups = words_for_clip([seg(8.0, 16.0, "aaaa bbbb cccc dddd")], 0.0, 12.0)
    assert [w.text for w in groups[0]] == ["aaaa", "bbbb"]
    assert max(w.end for w in groups[0]) <= 12.0


def test_every_time_stays_inside_the_clip():
    groups = words_for_clip([seg(9.0, 21.0, "a lot of words in one long segment here")], 10.0, 20.0)
    for w in groups[0]:
        assert 0.0 <= w.start < w.end <= 10.0


def test_segment_without_an_end_time_still_gets_a_readable_duration():
    groups = words_for_clip([TranscriptSegment(start=2.0, end=None, text="one two three")], 0.0, 10.0)
    assert groups and groups[0][-1].end > groups[0][0].start


def test_invalid_clip_range_raises():
    with pytest.raises(ValueError):
        words_for_clip([seg(0, 1, "x")], 5.0, 5.0)


def test_words_keep_the_original_wording_by_default():
    groups = words_for_clip([seg(0, 4, "i think the the plan")], 0.0, 10.0)
    assert [w.text for w in groups[0]] == ["i", "think", "the", "the", "plan"]


def test_text_correction_is_opt_in_and_minimal():
    assert correct_words(["i", "think", "the", "the", "plan", "i'm", "sure"]) == [
        "I", "think", "the", "plan", "I'm", "sure",
    ]
    groups = words_for_clip([seg(0, 4, "i think the the plan")], 0.0, 10.0, correct_text=True)
    assert [w.text for w in groups[0]] == ["I", "think", "the", "plan"]


# --- phrasing ---------------------------------------------------------------------------------


def make_words(count, text="word", step=0.5):
    return [word(f"{text}{i}", i * step, (i + 1) * step) for i in range(count)]


def test_cues_respect_words_per_line_and_line_count(style):
    cues = group_into_cues([make_words(30)], style, 1080)
    assert len(cues) > 1
    for cue in cues:
        assert len(cue.lines) <= style.max_lines
        assert all(len(line) <= style.max_words_per_line for line in cue.lines)


def test_no_words_are_lost_or_reordered(style):
    words = make_words(23)
    cues = group_into_cues([words], style, 1080)
    assert [w for cue in cues for w in cue.words] == words


def test_a_long_sentence_is_split_evenly_without_one_word_leftovers(style):
    cues = group_into_cues([make_words(9)], style, 1080)  # 9 words, 8 fit in a cue
    assert sorted(len(cue.words) for cue in cues) == [4, 5]


def test_sentences_are_split_apart(style):
    words = [word("Hi.", 0, 1), word("How", 1, 2), word("are", 2, 3), word("you?", 3, 4)]
    cues = group_into_cues([words], style, 1080)
    assert [cue.text for cue in cues] == ["Hi.", "How are you?"]


def test_lines_are_narrow_enough_for_the_frame(style):
    long_words = [word("extraordinarily", i, i + 1) for i in range(6)]
    cues = group_into_cues([long_words], style, 1080)
    limit = int((1080 - 2 * style.side_margin_px) / (style.font_size * 0.58))
    for cue in cues:
        for line in cue.lines:
            assert len(line) == 1 or len(" ".join(w.text for w in line)) <= limit


def test_one_word_per_line_setting(style):
    style.max_words_per_line = 1
    style.max_lines = 1
    cues = group_into_cues([make_words(3)], style, 1080)
    assert [len(c.words) for c in cues] == [1, 1, 1]


# --- overlap handling -----------------------------------------------------------------------


def test_overlapping_cues_are_shortened_so_two_are_never_visible_together():
    first = cue_of(word("a", 0.0, 3.0))
    second = cue_of(word("b", 2.0, 4.0))
    result = resolve_cue_overlaps([second, first])  # order does not matter
    assert [c.text for c in result] == ["a", "b"]
    assert result[0].end == pytest.approx(2.0)
    assert result[1].start == pytest.approx(2.0)


def test_a_cue_squeezed_to_nothing_is_dropped():
    first = cue_of(word("a", 1.0, 3.0))
    second = cue_of(word("b", 1.0, 2.0))
    # Same start time: the shorter cue is the one squeezed out by the longer one.
    assert [c.text for c in resolve_cue_overlaps([first, second])] == ["a"]


def test_full_build_produces_clip_relative_non_overlapping_cues(style):
    segments = [seg(100, 103, "The first line of speech."), seg(102.5, 106, "Then the second line.")]
    cues = build_subtitle_cues(segments, 100.0, 110.0, style, 1080)
    assert cues[0].start == pytest.approx(0.0)
    for earlier, later in zip(cues, cues[1:]):
        assert earlier.end <= later.start + 1e-9


# --- ASS text -------------------------------------------------------------------------------


def test_ass_colour_is_blue_green_red_order():
    assert ass_color("#FF0000") == "&H000000FF"
    assert ass_color("#FFD700") == "&H0000D7FF"
    assert ass_color("#000000", alpha=0x80) == "&H80000000"
    with pytest.raises(ValueError):
        ass_color("red")


@pytest.mark.parametrize(
    "seconds,expected",
    [(0, "0:00:00.00"), (1.234, "0:00:01.23"), (59.996, "0:01:00.00"), (3661.5, "1:01:01.50"), (-1, "0:00:00.00")],
)
def test_ass_time_format(seconds, expected):
    assert format_ass_time(seconds) == expected


def test_ass_text_cannot_inject_override_codes():
    assert escape_ass_text("a {\\b1}bold{\\b0} \\N trick") == "a (/b1)bold(/b0) /N trick"
    assert escape_ass_text("two\nlines  here") == "two lines here"


def test_document_uses_frame_size_and_position(style):
    cues = [cue_of(word("Hello", 0.0, 1.0), word("world", 1.0, 2.0))]
    text = render_ass_document(cues, style, 1080, 1920)
    assert "PlayResX: 1080" in text and "PlayResY: 1920" in text
    style_line = next(line for line in text.splitlines() if line.startswith("Style: Default"))
    fields = style_line.split(",")
    assert fields[1] == "Arial" and fields[2] == "64"
    assert fields[3] == "&H00FFFFFF"  # text colour
    assert fields[-5] == "2"  # lower-third = bottom centre
    assert fields[-2] == "420"  # bottom margin keeps text above the platform UI


@pytest.mark.parametrize("position,alignment", [("top", "8"), ("middle", "5"), ("lower_third", "2")])
def test_position_maps_to_alignment(style, position, alignment):
    style.position = position
    text = render_ass_document([cue_of(word("Hi", 0, 1))], style, 1080, 1920)
    style_line = next(line for line in text.splitlines() if line.startswith("Style: Default"))
    assert style_line.split(",")[-5] == alignment


def test_word_highlight_makes_one_event_per_word(style):
    cue = cue_of(word("one", 0.0, 1.0), word("two", 1.0, 2.0), word("three", 2.0, 3.0))
    events = [l for l in render_ass_document([cue], style, 1080, 1920).splitlines() if l.startswith("Dialogue")]
    assert len(events) == 3
    assert "{\\1c&H00D7FF&}one{\\r} two three" in events[0]
    assert "one {\\1c&H00D7FF&}two{\\r} three" in events[1]
    assert events[0].startswith("Dialogue: 0,0:00:00.00,0:00:01.00,")  # events are back to back
    assert events[1].startswith("Dialogue: 0,0:00:01.00,0:00:02.00,")


def test_without_highlight_there_is_one_event_per_cue(style):
    style.word_highlight = False
    cue = SubtitleCue(((word("one", 0, 1), word("two", 1, 2)), (word("three", 2, 3),)))
    events = [l for l in render_ass_document([cue], style, 1080, 1920).splitlines() if l.startswith("Dialogue")]
    assert len(events) == 1
    assert events[0].endswith(",,one two\\Nthree")


def test_a_word_too_wide_for_the_frame_gets_a_smaller_font(style):
    style.word_highlight = False
    cue = cue_of(word("x" * 60, 0, 1))
    event = next(l for l in render_ass_document([cue], style, 1080, 1920).splitlines() if l.startswith("Dialogue"))
    assert "{\\fs" in event


# --- FFmpeg filter text ---------------------------------------------------------------------


def test_filter_path_escaping_for_a_windows_drive():
    assert escape_filter_path(Path("C:/temp/subtitles/a.ass")) == "C\\\\:/temp/subtitles/a.ass"
    assert ass_filter_expression(Path("C:/temp/a.ass")) == "ass=filename=C\\\\:/temp/a.ass"


def test_filter_path_escaping_of_special_characters():
    escaped = escape_filter_path(Path("/tmp/it's a, [test];x/a.ass"))
    assert "\\\\\\'" in escaped  # apostrophe: escaped at both layers
    assert "\\," in escaped and "\\[" in escaped and "\\]" in escaped and "\\;" in escaped
    assert " " in escaped  # spaces need no escaping when no shell is involved


# --- writing the file -----------------------------------------------------------------------


def test_create_subtitle_file_writes_a_valid_ass_file(tmp_path, style):
    out = tmp_path / "sub" / "clip.ass"
    result = create_subtitle_file([seg(10, 14, "Hello there my friend.")], 10.0, 20.0, out, style, 1080, 1920)
    assert result.path == out and out.exists()
    assert result.cue_count >= 1 and result.word_count == 4
    text = out.read_text(encoding="utf-8")
    assert text.startswith("[Script Info]") and "[Events]" in text and "Hello" in text


def test_a_clip_with_no_transcript_text_raises_a_clear_error(tmp_path, style):
    with pytest.raises(SubtitleError, match="no text"):
        create_subtitle_file([seg(100, 105, "far away")], 10.0, 20.0, tmp_path / "c.ass", style, 1080, 1920)


def test_unwritable_location_raises_subtitle_error(tmp_path, style):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(SubtitleError):
        create_subtitle_file([seg(0, 4, "Hello there")], 0.0, 10.0, blocker / "c.ass", style, 1080, 1920)


# --- configuration --------------------------------------------------------------------------


def test_new_subtitle_settings_have_defaults_and_validate():
    config = AppConfig()
    config.validate()
    assert config.subtitles.side_margin_px == 64 and config.subtitles.top_margin_px == 250
    config.subtitles.side_margin_px = 999
    with pytest.raises(ConfigError):
        config.validate()


def test_old_config_files_without_the_new_keys_still_load():
    data = AppConfig().to_dict()
    for key in ("top_margin_px", "side_margin_px", "bold"):
        del data["subtitles"][key]
    AppConfig.from_dict(data).validate()


# --- command line ---------------------------------------------------------------------------


def test_subtitles_flag_needs_a_transcript_and_a_video():
    import main

    with pytest.raises(SystemExit):
        main.main(["--video", "x.mp4", "--subtitles"])
    with pytest.raises(SystemExit):
        main.main(["--transcript", "t.srt", "--subtitles"])


# --- a real render (skipped when FFmpeg or libass is missing) -------------------------------


def _ffmpeg_has_ass():
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    out = subprocess.run([ffmpeg, "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    return any(line.split()[1:2] == ["ass"] for line in out.splitlines())


@pytest.mark.skipif(not (_ffmpeg_has_ass() and shutil.which("ffprobe")), reason="needs FFmpeg with libass")
def test_real_render_burns_subtitles_into_a_1080x1920_clip(tmp_path):
    from input.video_probe import probe_video
    from processing.vertical_cropper import render_vertical_clip

    source = tmp_path / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=0x303030:s=640x360:r=30:d=4",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(source)],
        check=True,
    )
    config = AppConfig()
    config.durations.min_seconds = 1.0
    config.export.preset = "ultrafast"
    config.subtitles.word_highlight = False
    subs = create_subtitle_file(
        [seg(0.5, 3.5, "Burned in subtitle text")], 0.0, 4.0, tmp_path / "odd name, [1]" / "c.ass",
        config.subtitles, config.vertical.width, config.vertical.height,
    )

    plain = render_vertical_clip(source, 0.0, 4.0, tmp_path / "plain.mp4", config, source_info=probe_video(source))
    burned = render_vertical_clip(
        source, 0.0, 4.0, tmp_path / "burned.mp4", config, source_info=probe_video(source), subtitle_file=subs.path
    )
    assert (burned.width, burned.height) == (1080, 1920) and burned.has_audio

    def frame(video, name):
        out = tmp_path / name
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", "2.0", "-i", str(video),
             "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", str(out)],
            check=True,
        )
        return out.read_bytes()

    # Subtitles are on screen at 2.0 s, so the burned frame differs from the plain one;
    # at 0.1 s (before the first cue) no subtitle is shown, so... only the 2.0 s frame is compared.
    assert frame(plain.path, "p.raw") != frame(burned.path, "b.raw")


# --------------------------------------------------------------------------- #
# Sound descriptions such as [Music] are left out of the burned-in text only
# --------------------------------------------------------------------------- #
def test_strip_sound_cues_removes_bracket_tags_and_music_notes():
    from processing.subtitle_renderer import strip_sound_cues

    assert strip_sound_cues("[Music] hello there [Applause]") == "hello there"
    assert strip_sound_cues("\u266a la la \u266a we go") == "la la we go"
    assert strip_sound_cues("so [Music] it begins") == "so it begins"
    assert strip_sound_cues("[Music]") == ""


def test_strip_sound_cues_keeps_round_brackets_and_normal_text():
    from processing.subtitle_renderer import strip_sound_cues

    assert strip_sound_cues("well (by the way) it works") == "well (by the way) it works"


def test_words_for_clip_drops_sound_cues_by_default():
    groups = words_for_clip([seg(0.0, 4.0, "[Music] hello world")], 0.0, 10.0)
    assert [w.text for w in groups[0]] == ["hello", "world"]


def test_segment_with_only_a_sound_cue_adds_nothing():
    groups = words_for_clip([seg(0.0, 3.0, "[Music]"), seg(3.0, 6.0, "real words")], 0.0, 10.0)
    assert len(groups) == 1 and [w.text for w in groups[0]] == ["real", "words"]


def test_sound_cues_can_be_kept_when_turned_off():
    groups = words_for_clip([seg(0.0, 4.0, "[Music] hello")], 0.0, 10.0, remove_sound_cues=False)
    assert [w.text for w in groups[0]] == ["[Music]", "hello"]


def test_build_cues_follow_the_config_switch():
    from config import SubtitleConfig
    from processing.subtitle_renderer import build_subtitle_cues

    segments = [seg(0.0, 4.0, "[Music] hello world")]
    on = build_subtitle_cues(segments, 0.0, 10.0, SubtitleConfig(), 1080)
    off = build_subtitle_cues(segments, 0.0, 10.0, SubtitleConfig(remove_sound_cues=False), 1080)
    assert "[Music]" not in " ".join(c.text for c in on)
    assert "[Music]" in " ".join(c.text for c in off)


def test_ai_side_text_still_contains_sound_cues():
    # The transcript object (what the chunker/AI reads) is never changed by the subtitle step.
    segment = seg(0.0, 4.0, "[Music] hello world")
    words_for_clip([segment], 0.0, 10.0)
    assert segment.text == "[Music] hello world"
