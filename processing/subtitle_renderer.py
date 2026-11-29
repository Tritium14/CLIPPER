"""Burned-in subtitles (Stage 9): transcript segments -> timed cues -> an ASS file.

The subtitle file is burned into the video by FFmpeg's ``ass`` filter in the SAME
encode as the cut and the vertical formatting (see vertical_cropper.py), so the
video is still encoded only once.

Pipeline inside this module (every step is a plain function and is unit tested):

  1. words_for_clip()      transcript segments -> timed words, relative to the clip
                           start (clip start = 0:00) and clamped to the clip length.
  2. group_into_cues()     words -> short phrases (cues) of at most
                           ``max_words_per_line`` x ``max_lines`` words, never wider
                           than the frame, split at sentence ends first.
  3. resolve_cue_overlaps() no two cues are on screen at the same time.
  4. render_ass_document() cues -> ASS text (style, position, optional word highlight).
  5. ass_filter_expression() the escaped FFmpeg filter text that burns the file in.

Timing note: a transcript only gives a start and end for each SEGMENT, not for each
word. Word times inside a segment are therefore estimated by spreading the segment's
time over its words in proportion to their length. Segment-level timing is exact;
the word highlight is an estimate.

Wording: the transcript text is used exactly as written unless
``subtitles.correct_text`` is turned on (see correct_words()). The one exception is sound
descriptions such as "[Music]", which are left out of the burned-in text
(``subtitles.remove_sound_cues``, on by default; see strip_sound_cues()). The AI still
receives the transcript with them.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from config import SubtitleConfig
from input.transcript_models import TranscriptSegment
from processing.processing_errors import SubtitleError

logger = logging.getLogger(__name__)

# A word is never shown for less than this when its segment is very short.
MIN_SECONDS_PER_WORD = 0.12
# Cues or highlight steps shorter than this are dropped (they would be invisible).
MIN_CUE_SECONDS = 0.04
# Average width of a bold character as a fraction of the font size (a safe over-estimate).
AVERAGE_CHAR_WIDTH_EM = 0.58
# Smallest font size used when a single very long word has to be shrunk to fit.
MIN_FONT_SIZE = 24

# ASS alignment numbers (numpad layout): 2 = bottom centre, 5 = middle centre, 8 = top centre.
_ALIGNMENT = {"lower_third": 2, "middle": 5, "top": 8}
_SENTENCE_END = re.compile(r"[.!?\u2026]+[\"')\]\u201d\u2019]*$")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
# Sound descriptions in square brackets ("[Music]", "[Applause]", "[Laughter]") and music-note symbols.
_SOUND_CUE = re.compile(r"\[[^\]]*\]|[\u266a\u266b\u266c]")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SubtitleWord:
    """One word with its time inside the clip (seconds from the clip start)."""

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class SubtitleCue:
    """One piece of text shown at a time: one to ``max_lines`` lines of words."""

    lines: Tuple[Tuple[SubtitleWord, ...], ...]

    @property
    def words(self) -> Tuple[SubtitleWord, ...]:
        return tuple(word for line in self.lines for word in line)

    @property
    def start(self) -> float:
        return self.lines[0][0].start

    @property
    def end(self) -> float:
        return self.lines[-1][-1].end

    @property
    def text(self) -> str:
        return " ".join(word.text for word in self.words)


@dataclass(frozen=True)
class SubtitleFile:
    """Result of writing a subtitle file."""

    path: Path
    cue_count: int
    word_count: int


# --------------------------------------------------------------------------- #
# Text handling
# --------------------------------------------------------------------------- #
def _clean_token(token: str) -> str:
    return _CONTROL_CHARS.sub("", token).strip()


def strip_sound_cues(text: str) -> str:
    """Remove sound descriptions such as "[Music]" or "[Applause]" (and music-note symbols) from text.

    Only used for the burned-in subtitles. The transcript sent to the AI keeps these words.
    Text in round brackets is left alone because it can be real speech.
    """
    return " ".join(_SOUND_CUE.sub(" ", text).split())


def correct_words(words: Sequence[str]) -> List[str]:
    """Optional light text correction (only used when subtitles.correct_text is on).

    Deliberately tiny and predictable: a standalone lowercase "i" (and "i'm", "i'll",
    "i've", "i'd") becomes capital I, and a word repeated straight after itself
    ("the the") is shown once. Nothing is reworded.
    """
    result: List[str] = []
    for word in words:
        fixed = re.sub(r"^i(?=$|['\u2019])", "I", word)
        bare = re.sub(r"\W+", "", fixed).lower()
        previous = re.sub(r"\W+", "", result[-1]).lower() if result else ""
        if bare and bare == previous and bare.isalpha():
            continue
        result.append(fixed)
    return result


# --------------------------------------------------------------------------- #
# Step 1: timing relative to the clip
# --------------------------------------------------------------------------- #
def _segment_word_times(segment: TranscriptSegment, tokens: Sequence[str]) -> List[Tuple[str, float, float]]:
    """Spread a segment's time over its words in proportion to their length (absolute seconds)."""
    start = segment.start
    duration = max(segment.effective_end - segment.start, MIN_SECONDS_PER_WORD * len(tokens))
    weights = [len(token) + 1 for token in tokens]
    total = float(sum(weights))
    timed: List[Tuple[str, float, float]] = []
    cursor = start
    for token, weight in zip(tokens, weights):
        step = duration * weight / total
        timed.append((token, cursor, cursor + step))
        cursor += step
    return timed


def words_for_clip(
    segments: Sequence[TranscriptSegment],
    clip_start: float,
    clip_end: float,
    correct_text: bool = False,
    remove_sound_cues: bool = True,
) -> List[List[SubtitleWord]]:
    """Timed words for one clip, with times relative to the clip start (0 = clip start).

    One inner list per transcript segment that has words inside the clip. A word belongs
    to the clip when its midpoint is inside [clip_start, clip_end), so a segment that
    only partly overlaps the clip contributes just the words that are actually heard.
    Times are shifted by -clip_start and clamped to [0, clip_end - clip_start].
    With remove_sound_cues, tags like "[Music]" are dropped before the words are timed, so
    they are never shown (a segment with nothing else in it adds no subtitle at all).

    Raises:
        ValueError: if clip_end <= clip_start.
    """
    if clip_end <= clip_start:
        raise ValueError(f"Clip end ({clip_end}) must be after its start ({clip_start}).")
    clip_length = clip_end - clip_start

    groups: List[List[SubtitleWord]] = []
    for segment in segments:
        if segment.effective_end < clip_start - 1e-9 and segment.start < clip_start:
            continue  # entirely before the clip
        if segment.start >= clip_end:
            continue  # entirely after the clip
        text = strip_sound_cues(segment.text) if remove_sound_cues else segment.text
        tokens = [t for t in (_clean_token(raw) for raw in text.split()) if t]
        if correct_text:
            tokens = correct_words(tokens)
        if not tokens:
            continue
        words: List[SubtitleWord] = []
        for token, start, end in _segment_word_times(segment, tokens):
            midpoint = (start + end) / 2
            if not (clip_start <= midpoint < clip_end):
                continue
            rel_start = min(max(start - clip_start, 0.0), clip_length)
            rel_end = min(max(end - clip_start, 0.0), clip_length)
            if rel_end - rel_start <= 0:
                continue
            words.append(SubtitleWord(token, rel_start, rel_end))
        if words:
            groups.append(words)
    return groups


# --------------------------------------------------------------------------- #
# Step 2: phrasing
# --------------------------------------------------------------------------- #
def max_line_chars(subtitles: SubtitleConfig, frame_width: int) -> int:
    """Most characters that fit on one line inside the side margins (an estimate, never below 8)."""
    usable = frame_width - 2 * subtitles.side_margin_px
    return max(int(usable / (subtitles.font_size * AVERAGE_CHAR_WIDTH_EM)), 8)


def _split_evenly(items: Sequence, parts: int) -> List[Sequence]:
    """Split a sequence into ``parts`` consecutive chunks whose sizes differ by at most one."""
    base, extra = divmod(len(items), parts)
    chunks, cursor = [], 0
    for index in range(parts):
        size = base + (1 if index < extra else 0)
        chunks.append(items[cursor:cursor + size])
        cursor += size
    return chunks


def _split_sentences(words: Sequence[SubtitleWord]) -> List[List[SubtitleWord]]:
    """Split after words that end a sentence, so a cue rarely mixes two sentences."""
    sentences: List[List[SubtitleWord]] = [[]]
    for word in words:
        sentences[-1].append(word)
        if _SENTENCE_END.search(word.text):
            sentences.append([])
    return [s for s in sentences if s]


def _lines_for_group(group: Sequence[SubtitleWord], subtitles: SubtitleConfig, line_chars: int):
    """Balanced lines for one phrase, or None if they would not fit the frame width."""
    line_count = min(subtitles.max_lines, math.ceil(len(group) / subtitles.max_words_per_line))
    lines = _split_evenly(group, line_count)
    for line in lines:
        text_length = len(" ".join(w.text for w in line))
        if len(line) > 1 and text_length > line_chars:
            return None  # too wide; the caller tries more, smaller phrases
    return [tuple(line) for line in lines]


def _group_sentence(sentence: Sequence[SubtitleWord], subtitles: SubtitleConfig, line_chars: int) -> List[SubtitleCue]:
    """Split one sentence into the fewest balanced, frame-wide-safe cues."""
    per_cue = subtitles.max_words_per_line * subtitles.max_lines
    count = len(sentence)
    for parts in range(math.ceil(count / per_cue), count + 1):
        cues: List[SubtitleCue] = []
        for group in _split_evenly(sentence, parts):
            lines = _lines_for_group(group, subtitles, line_chars)
            if lines is None:
                break
            cues.append(SubtitleCue(tuple(lines)))
        else:
            return cues
    # Every word on its own is the last resort (a single too-long word is shrunk at render time).
    return [SubtitleCue(((word,),)) for word in sentence]


def group_into_cues(
    word_groups: Sequence[Sequence[SubtitleWord]], subtitles: SubtitleConfig, frame_width: int
) -> List[SubtitleCue]:
    """Break each segment's words into short, readable cues.

    A cue holds at most ``max_words_per_line`` words per line and ``max_lines`` lines.
    Sentences are split first, and a long sentence is divided into evenly sized cues
    (no one-word leftovers). Lines are also kept narrow enough to fit the frame.
    """
    line_chars = max_line_chars(subtitles, frame_width)
    cues: List[SubtitleCue] = []
    for words in word_groups:
        for sentence in _split_sentences(words):
            cues.extend(_group_sentence(sentence, subtitles, line_chars))
    return cues


# --------------------------------------------------------------------------- #
# Step 3: no overlapping cues
# --------------------------------------------------------------------------- #
def _clamp_cue(cue: SubtitleCue, new_end: float) -> SubtitleCue:
    lines = tuple(
        tuple(SubtitleWord(w.text, min(w.start, new_end), min(w.end, new_end)) for w in line)
        for line in cue.lines
    )
    return SubtitleCue(lines)


def resolve_cue_overlaps(cues: Sequence[SubtitleCue]) -> List[SubtitleCue]:
    """Order cues by start time and shorten any cue that runs into the next one.

    Rolling captions often overlap by a fraction of a second; showing two cues at once
    would stack text on top of itself. A cue squeezed to almost nothing is dropped.
    """
    ordered = sorted(cues, key=lambda cue: (cue.start, cue.end))
    result: List[SubtitleCue] = []
    for index, cue in enumerate(ordered):
        if index + 1 < len(ordered) and cue.end > ordered[index + 1].start:
            cue = _clamp_cue(cue, ordered[index + 1].start)
        if cue.end - cue.start >= MIN_CUE_SECONDS:
            result.append(cue)
        else:
            logger.debug("Dropped a cue squeezed out by the next one: %r", cue.text)
    return result


def build_subtitle_cues(
    segments: Sequence[TranscriptSegment],
    clip_start: float,
    clip_end: float,
    subtitles: SubtitleConfig,
    frame_width: int,
) -> List[SubtitleCue]:
    """Transcript segments -> final, non-overlapping cues for one clip (times relative to the clip)."""
    groups = words_for_clip(
        segments, clip_start, clip_end,
        correct_text=subtitles.correct_text,
        remove_sound_cues=subtitles.remove_sound_cues,
    )
    return resolve_cue_overlaps(group_into_cues(groups, subtitles, frame_width))


# --------------------------------------------------------------------------- #
# Step 4: the ASS document
# --------------------------------------------------------------------------- #
def ass_color(hex_color: str, alpha: int = 0) -> str:
    """'#RRGGBB' -> ASS colour text '&HAABBGGRR' (ASS stores blue, green, red; alpha 0 = opaque)."""
    value = hex_color.strip().lstrip("#")
    if not re.fullmatch(r"[0-9A-Fa-f]{6}", value):
        raise ValueError(f"Not a #RRGGBB colour: {hex_color!r}")
    red, green, blue = value[0:2], value[2:4], value[4:6]
    return f"&H{alpha:02X}{blue}{green}{red}".upper()


def format_ass_time(seconds: float) -> str:
    """Seconds -> ASS time 'H:MM:SS.cc' (centiseconds, rounded, never negative)."""
    centis = max(int(round(seconds * 100)), 0)
    hours, rest = divmod(centis, 360000)
    minutes, rest = divmod(rest, 6000)
    secs, cs = divmod(rest, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    """Make text safe inside an ASS event: no override blocks, no backslash codes, one line."""
    cleaned = text.replace("\\", "/").replace("{", "(").replace("}", ")")
    return " ".join(cleaned.split())


def _style_margins(subtitles: SubtitleConfig, frame_height: int) -> Tuple[int, int]:
    """(left/right margin, vertical margin) in output pixels for the configured position."""
    if subtitles.position == "top":
        vertical = subtitles.top_margin_px
    elif subtitles.position == "middle":
        vertical = 0  # ignored by ASS for middle alignment
    else:
        vertical = subtitles.bottom_margin_px
    return subtitles.side_margin_px, min(vertical, frame_height // 2)


def _cue_font_size(cue: SubtitleCue, subtitles: SubtitleConfig, frame_width: int) -> Optional[int]:
    """A smaller font size if the cue's widest line would not fit; None when the style size is fine."""
    usable = frame_width - 2 * subtitles.side_margin_px
    widest = max(len(" ".join(word.text for word in line)) for line in cue.lines)
    needed = widest * subtitles.font_size * AVERAGE_CHAR_WIDTH_EM
    if needed <= usable:
        return None
    return max(int(subtitles.font_size * usable / needed), MIN_FONT_SIZE)


def _event_text(cue: SubtitleCue, highlight_index: Optional[int], subtitles: SubtitleConfig, frame_width: int) -> str:
    """Event text for a cue; the word at highlight_index (if any) is shown in the highlight colour."""
    # Override tags take the short '&HBBGGRR&' form (the style line uses the 8-digit '&HAABBGGRR').
    highlight = f"{{\\1c&H{ass_color(subtitles.highlight_color)[4:]}&}}"
    reset = "{\\r}"
    index = 0
    rendered_lines = []
    for line in cue.lines:
        parts = []
        for word in line:
            text = escape_ass_text(word.text)
            if highlight_index is not None and index == highlight_index:
                text = f"{highlight}{text}{reset}"
            parts.append(text)
            index += 1
        rendered_lines.append(" ".join(parts))
    size = _cue_font_size(cue, subtitles, frame_width)
    prefix = f"{{\\fs{size}}}" if size else ""
    body = "\\N".join(rendered_lines)
    # \r would also reset the font-size override, so repeat it after each reset.
    if prefix and highlight_index is not None:
        body = body.replace(reset, reset + prefix)
    return prefix + body


def _dialogue(start: float, end: float, text: str) -> str:
    return f"Dialogue: 0,{format_ass_time(start)},{format_ass_time(end)},Default,,0,0,0,,{text}"


def render_ass_document(
    cues: Sequence[SubtitleCue], subtitles: SubtitleConfig, frame_width: int, frame_height: int
) -> str:
    """The complete text of an ASS subtitle file for these cues.

    The script resolution equals the output frame, so font sizes and margins in the
    configuration are real output pixels. With ``word_highlight`` on, each cue becomes
    one event per word, with the spoken word in the highlight colour; otherwise one
    event per cue.
    """
    side, vertical = _style_margins(subtitles, frame_height)
    font = subtitles.font.replace(",", " ").strip()
    style = ",".join(
        [
            "Style: Default", font, str(subtitles.font_size),
            ass_color(subtitles.text_color),      # PrimaryColour
            ass_color(subtitles.text_color),      # SecondaryColour (unused: no karaoke tags)
            ass_color(subtitles.outline_color),   # OutlineColour
            ass_color(subtitles.outline_color, alpha=0x80),  # BackColour (shadow)
            "-1" if subtitles.bold else "0", "0", "0", "0",   # bold, italic, underline, strikeout
            "100", "100", "0", "0",               # scale x/y, spacing, angle
            "1", str(subtitles.outline_width), "2",  # border style (outline), outline, shadow
            str(_ALIGNMENT[subtitles.position]), str(side), str(side), str(vertical), "1",
        ]
    )
    lines = [
        "[Script Info]",
        "; Generated by CLIPPER (Stage 9)",
        "ScriptType: v4.00+",
        f"PlayResX: {frame_width}",
        f"PlayResY: {frame_height}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        style,
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for cue in cues:
        words = cue.words
        if not subtitles.word_highlight:
            lines.append(_dialogue(cue.start, cue.end, _event_text(cue, None, subtitles, frame_width)))
            continue
        for index, word in enumerate(words):
            step_start = cue.start if index == 0 else word.start
            step_end = words[index + 1].start if index + 1 < len(words) else cue.end
            if step_end - step_start < MIN_CUE_SECONDS:
                continue
            lines.append(_dialogue(step_start, step_end, _event_text(cue, index, subtitles, frame_width)))
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Step 5: FFmpeg filter text
# --------------------------------------------------------------------------- #
def escape_filter_path(path: Path) -> str:
    """Escape a file path for use as the value of ``ass=filename=`` inside an FFmpeg filter graph.

    FFmpeg parses a filter graph in two layers, and both treat \\ ' and some other
    characters specially, so the text is escaped twice. Forward slashes are used on
    every OS. A Windows path such as C:\\temp\\a.ass becomes ``C\\\\:/temp/a.ass``
    (the drive-letter colon would otherwise end the option).
    """
    text = Path(path).as_posix()
    # Layer 1: the filter's own option parser (\ ' and the ':' option separator).
    for char in ("\\", "'", ":"):
        text = text.replace(char, "\\" + char)
    # Layer 2: the filter graph parser (\ ' and the , ; [ ] separators).
    for char in ("\\", "'", ",", ";", "[", "]"):
        text = text.replace(char, "\\" + char)
    return text


def ass_filter_expression(path: Path) -> str:
    """The FFmpeg filter that burns the ASS file at ``path`` into the video."""
    return f"ass=filename={escape_filter_path(path)}"


# --------------------------------------------------------------------------- #
# Putting it together
# --------------------------------------------------------------------------- #
def create_subtitle_file(
    segments: Sequence[TranscriptSegment],
    clip_start: float,
    clip_end: float,
    output: Path,
    subtitles: SubtitleConfig,
    frame_width: int,
    frame_height: int,
) -> SubtitleFile:
    """Build the subtitles for one clip and write them to ``output`` (an .ass file).

    Raises:
        SubtitleError: the clip has no transcript text, or the file cannot be written.
    """
    try:
        cues = build_subtitle_cues(segments, clip_start, clip_end, subtitles, frame_width)
    except ValueError as exc:
        raise SubtitleError(f"Cannot build subtitles: {exc}") from exc
    if not cues:
        raise SubtitleError(
            f"The transcript has no text between {clip_start:.1f}s and {clip_end:.1f}s, so this clip "
            "cannot get subtitles."
        )
    document = render_ass_document(cues, subtitles, frame_width, frame_height)
    output = Path(output)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(document, encoding="utf-8")
    except OSError as exc:
        raise SubtitleError(f"Cannot write the subtitle file '{output}': {exc}") from exc
    word_count = sum(len(cue.words) for cue in cues)
    logger.info("Subtitles written: %s (%d cue(s), %d word(s))", output, len(cues), word_count)
    return SubtitleFile(output, len(cues), word_count)
