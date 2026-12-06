# CLIPPER

**CLIPPER** is a command-line tool for finding promising short-form video moments from a timestamped transcript, refining their boundaries, ranking them, and cutting them from the original video. It can also format selected moments as full-frame **9:16 vertical videos** with **burned-in subtitles** using FFmpeg.

The AI works from the transcript: it suggests moments and rates their potential. Python then validates the suggestions, improves their start and end times, calculates the final scores, resolves overlaps, and controls the video-rendering steps.

> **Important:** CLIPPER does not currently generate a transcript for you. Supply an SRT, VTT, or timestamped text transcript. Subtitles are burned in from that transcript (`--subtitles`); wording is never changed unless you turn on `subtitles.correct_text`.

---

## Contents

- [What it does](#what-it-does)
- [Pipeline overview](#pipeline-overview)
- [Requirements](#requirements)
- [Installation](#installation)
- [First-time setup](#first-time-setup)
- [AI provider setup](#ai-provider-setup)
- [Quick start](#quick-start)
- [CLI reference](#cli-reference)
- [Common workflows](#common-workflows)
- [Transcript formats](#transcript-formats)
- [Configuration](#configuration)
- [Vertical video formatting](#vertical-video-formatting)
- [Burned-in subtitles](#burned-in-subtitles)
- [Saved data and output locations](#saved-data-and-output-locations)
- [Clip database (CSV)](#clip-database-csv)
- [Logging and privacy](#logging-and-privacy)
- [Troubleshooting](#troubleshooting)
- [Usage tips](#usage-tips)
- [Running tests](#running-tests)
- [Project structure](#project-structure)
- [Current limitations](#current-limitations)

---

## What it does

- Accepts a local video file or a supported video URL.
- Reads timestamped transcripts in SRT, WebVTT, or timestamped plain-text format.
- Splits long transcripts into overlapping chunks so they can be analyzed within a model's context limit.
- Asks an AI model to suggest highlight candidates and provide quality ratings.
- Validates AI suggestions in Python rather than trusting model output blindly.
- Refines clip boundaries around natural sentence or pause boundaries and enforces duration limits.
- Scores candidates, handles overlapping suggestions, and selects the highest-ranked clips.
- Saves intermediate results as JSON so later stages can be run without repeating earlier AI requests.
- Cuts selected ranges from the original source video.
- Formats selected ranges as 9:16 vertical video with either center cropping or a blurred-background layout.
- Burns synchronized subtitles (from your transcript, with optional word highlighting) into the vertical clips, in the same single encode.
- Exports finished subtitled clips to the output folder, never overwrites existing files, skips clips already exported on an earlier run, and retries failed ones.
- Records every clip in a crash-safe CSV database (`clips_database.csv`) that is updated as each clip starts, finishes, or fails.
- Uses FFmpeg/ffprobe to inspect, encode, and verify video files.

### What the AI sees

The highlight detector sends transcript text and timestamps to the configured AI provider. The detector module describes the video as context, but the AI does **not** inspect the actual video frames in this pipeline. As a result, the quality of the suggestions depends heavily on the transcript being accurate and correctly synchronized with the video.

---

## Pipeline overview

The main pipeline is deliberately divided into reusable stages:

| Stage | CLI flag | What happens | Saved result |
|---|---|---|---|
| 1. Input | `--video`, `--transcript` | Resolve the source video, inspect its metadata, and parse the transcript. | Source video cache and metadata as applicable |
| 2. Detection | `--detect` | Ask the AI to identify possible highlights and rate them. | `data/candidates/<video>/candidates.json` |
| 3. Refinement | `--refine` | Move rough AI timestamps toward natural sentence boundaries, adjust padding, and reject clips that cannot meet duration rules. | `data/candidates/<video>/refined.json` |
| 4. Scoring and selection | `--select` | Calculate weighted scores, resolve overlaps, apply the score threshold, and rank the best clips. | `data/candidates/<video>/selected.json` |
| 5. Cutting | `--cut` | Extract the selected time ranges at the source video's frame size. | `temp/cuts/<video>/` by default |
| 6. Vertical rendering | `--vertical` | Extract and format selected ranges as 9:16 vertical video. | `temp/vertical/<video>/` by default |
| 7. Subtitled rendering and export | `--subtitles` | Extract, format 9:16, burn in subtitles in one encode, then copy the finished clip to the output folder. | `output_clips/<video>/` (final clips); `temp/subtitled/<video>/` while rendering |

The normal order is **detect → refine → select → cut, vertical-render, or subtitle-render**. When several stage flags are supplied in one command, `main.py` runs the requested stages in that order.

### Reusing saved stages

Intermediate results are saved in JSON. This means you can run detection once, inspect the saved results, and run later stages separately. For example, after a successful selection, you can render the saved selection with:

```bash
python main.py --video "source.mp4" --vertical
```

When a later stage needs an earlier result that was not created in the same command, CLIPPER loads the saved JSON file for that source. The video's folder matters: keep using the same video input (same YouTube URL, or the same local file) so the tool resolves the same per-video folder.

---

## Requirements

| Requirement | Needed for |
|---|---|
| Python **3.9 or newer** | Running the application |
| `requests` | Required HTTP client for AI-provider requests |
| FFmpeg (`ffmpeg`) | Cutting and encoding videos |
| FFprobe (`ffprobe`) | Reading video duration, dimensions, streams, and other metadata |
| FFmpeg build with the `subtitles` or `ass` filter (libass) | Required by the dependency check in this repository |
| `yt-dlp` | Downloading supported video URLs; not needed for local video files |
| `python-dotenv` | Loading values from a local `.env` file; optional at runtime |
| `pytest` | Running the test suite |
| `tkinter` | Optional; checked as an optional GUI-related dependency |

FFmpeg is an external program; installing the Python requirements does **not** install FFmpeg. Make sure both `ffmpeg` and `ffprobe` can be found on your system `PATH`. On Windows, use a full FFmpeg build that includes libass, then open a new terminal after updating `PATH`.

### Video inputs

Local video extensions accepted by the local-file loader:

`.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`, `.m4v`

The URL resolver currently validates YouTube URL forms, including regular watch URLs, `youtu.be` links, Shorts, embeds, and live URLs. URL downloading is handled by `yt-dlp`. Other sites are not currently registered as supported platforms in the downloader.

---

## Installation

Clone the repository and enter its directory:

```bash
git clone https://github.com/Tritium14/CLIPPER.git
cd CLIPPER
```

Create and activate a virtual environment (recommended):

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**

```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the Python packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install FFmpeg separately and verify that these commands work in a new terminal:

```bash
ffmpeg -version
ffprobe -version
```

---

## First-time setup

Generate the default configuration file:

```bash
python main.py --write-default-config
```

This creates `config.json` in the current working directory. It will **not** overwrite an existing file unless you explicitly add `--force`:

```bash
python main.py --write-default-config --force
```

> `--force` only controls overwriting the default configuration file. It does not force a video download, rerun every pipeline step, or overwrite rendered clips.

Run the dependency check:

```bash
python main.py --check
```

The check reports Python packages, FFmpeg, FFprobe, subtitle-filter support, and whether the configured AI provider has a usable model/key configuration. It does not send a test prompt to the AI service; use `--test-ai` for that.

Print the effective configuration:

```bash
python main.py --show-config
```

The displayed configuration does not contain API-key values.

---

## AI provider setup

CLIPPER uses an OpenAI-compatible chat-completions interface. Provider connection details are stored in `config.json`; secrets are read from environment variables when needed.

The provider presets currently included in `config.py` are:

| Provider | Default endpoint | Default model | API key |
|---|---|---|---|
| `ollama` | `http://localhost:11434/v1` | `llama3.1:8b` | Not required |
| `lmstudio` | `http://localhost:1234/v1` | `local-model` | Not required |
| `openrouter` | `https://openrouter.ai/api/v1` | `meta-llama/llama-3.3-70b-instruct:free` | Required via environment variable |
| `openai_compatible` | Set your own URL | Set your own model | Optional, depending on the server |

### Ollama

1. Install and start Ollama.
2. Make sure its local API is reachable at `http://localhost:11434`.
3. Download a model matching the configured model name, or change `ai.model` in `config.json` to a model you have installed.
4. Set `ai.provider` to `ollama`.

The default preset model is `llama3.1:8b`. Local model speed and output quality depend on your machine and the model you choose.

### LM Studio

1. Load a model in LM Studio.
2. Start LM Studio's local server and enable its OpenAI-compatible API.
3. Set `ai.provider` to `lmstudio`.
4. Set `ai.model` to the exact model identifier served by your LM Studio server if it differs from the default.

The default endpoint is `http://localhost:1234/v1`.

### OpenRouter

Set `ai.provider` to `openrouter` and provide the key in an environment variable named `OPENROUTER_API_KEY`.

**PowerShell (current terminal session):**

```powershell
$env:OPENROUTER_API_KEY = "your-api-key"
```

**Windows Command Prompt (current terminal session):**

```bat
set OPENROUTER_API_KEY=your-api-key
```

**Linux / macOS (current terminal session):**

```bash
export OPENROUTER_API_KEY="your-api-key"
```

Alternatively, create a local `.env` file in the project directory:

```dotenv
OPENROUTER_API_KEY=your-api-key
```

`python-dotenv` is included in `requirements.txt`, so the application can load `.env` automatically. Do not commit `.env` or share it publicly. The default OpenRouter model name uses the `:free` suffix, but free model availability, rate limits, and provider policies can change; check the provider before relying on a particular model.

### Other OpenAI-compatible servers

Set `ai.provider` to `openai_compatible`, then set `ai.base_url` and `ai.model` to values accepted by your server. If your server requires a key, set `ai.api_key_env` to the name of the environment variable containing that key.

### AI reliability settings

The `ai` section also supports:

- `request_timeout_seconds`: maximum wait for an individual request.
- `max_retries` and `retry_backoff_seconds`: retry behavior after temporary failures.
- `min_seconds_between_requests`: throttling between requests, useful for free-tier limits.
- `fallback_models`: model names attempted after the primary model fails.
- `chunk_max_chars` and `chunk_overlap_chars`: transcript chunk size and shared context between chunks.
- `candidates_per_chunk`: maximum number of suggestions retained from each transcript part.
- `request_json_mode`: opt-in JSON response mode for providers that support it. It is off by default for compatibility with local servers.

The client handles transient HTTP failures, retry delays, and fallback models. Authentication errors are surfaced rather than silently switching providers.

---

## Quick start

For a local video and a matching timestamped transcript, run the full pipeline:

```bash
python main.py --video "source.mp4" --transcript "transcript.srt" --detect --refine --select --vertical
```

This asks the AI for moments, refines them, selects the best clips, then renders the selected clips vertically.

To create ordinary cuts at the source video's frame size instead:

```bash
python main.py --video "source.mp4" --transcript "transcript.srt" --detect --refine --select --cut
```

To create both normal cuts and vertical versions in the same run:

```bash
python main.py --video "source.mp4" --transcript "transcript.srt" --detect --refine --select --cut --vertical
```

For URL input, replace the local path with a supported YouTube URL:

```bash
python main.py --video "https://www.youtube.com/watch?v=VIDEO_ID" --transcript "transcript.srt" --detect --refine --select --vertical
```

---

## CLI reference

Run this to see the parser's built-in help:

```bash
python main.py --help
```

All command-line options are listed below.

### General and setup flags

| Flag | Value | Description |
|---|---|---|
| `--config` | `PATH` | Use a specific JSON configuration file. Defaults to `config.json`. |
| `--write-default-config` | None | Write a default configuration file and exit. |
| `--force` | None | Allow `--write-default-config` to overwrite an existing file. Only applies to that operation. |
| `--check` | None | Check Python packages, FFmpeg, FFprobe, subtitle-filter support, and AI provider configuration. |
| `--test-ai` | None | Send a small test request to the configured AI provider. |
| `--show-config` | None | Print the effective configuration without API-key values. |
| `--no-export` | None | With `--subtitles`: keep the clip in `temp/` instead of copying it to the output folder. |
| `--overwrite` | None | With `--subtitles`: re-render clips already exported and replace existing output files (also set by `paths.overwrite_existing`). |
| `--metadata` | None | With `--subtitles`: write a `.txt` with title, description and hashtags next to each exported clip. |
| `--show-csv` | None | Print the clip database (`clips_database.csv` in the output folder) and exit. |
| `--verbose` | None | Show DEBUG-level log messages on the console. |

### Input flags

| Flag | Value | Description |
|---|---|---|
| `--video` | `PATH_OR_URL` | Load a local video file or download a supported video URL. |
| `--transcript` | `PATH` | Read an SRT, VTT, or timestamped plain-text transcript. |

### Analysis and selection flags

| Flag | Value | Description |
|---|---|---|
| `--detect` | None | Ask the AI to find highlight candidates. Requires `--transcript`. |
| `--refine` | None | Refine saved or newly detected candidate boundaries. Requires `--transcript`. |
| `--candidates` | `PATH` | Use this candidate JSON file with `--refine` when detection is not run in the same command. |
| `--select` | None | Score clips, resolve overlaps, and select the highest-ranked candidates. Requires `--transcript`. |
| `--clips` | `N` | Override the configured number of selected clips for this run. Must be at least 1. |
| `--min-score` | `SCORE` | Override the minimum score for this run. Valid range: 0–100. |

### Rendering flags

| Flag | Value | Description |
|---|---|---|
| `--cut` | None | Cut selected clips at the source video's frame size. Requires `--video`. |
| `--vertical` | None | Cut selected clips and format them as 9:16 vertical video. Requires `--video`. |
| `--subtitles` | None | Cut selected clips, format them as 9:16, and burn in subtitles, all in one encode. Requires `--video` and `--transcript`. Writes to `temp/subtitled/<video>/` so plain `--vertical` clips are not overwritten. |
| `--rank` | `N` | With `--cut`, `--vertical` or `--subtitles`, render only the selected clip with this rank. Ranks start at 1. |

### Important flag rules

- `--detect`, `--refine`, and `--select` all require `--transcript`.
- `--cut`, `--vertical` and `--subtitles` all require `--video`.
- `--subtitles` also requires `--transcript`, because the subtitle text and timing come from it.
- `--rank` is only valid with `--cut`, `--vertical` or `--subtitles`.
- `--refine` without `--detect` loads previously saved candidates. Use `--candidates PATH` to choose a specific candidate file.
- `--select` without `--refine` loads previously saved refined clips.
- `--cut`, `--vertical` or `--subtitles` without `--select` loads the previously saved selection for the current video's folder.
- `--clips` and `--min-score` override configuration values only for that invocation; they do not rewrite `config.json`.
- If `--config` points to a path that does not exist, the current entry point falls back to default settings. Create the file first with `--write-default-config --config PATH` to avoid accidentally running with defaults.

---

## Common workflows

### 1. Find and render the best clips in one command

```bash
python main.py --video "source.mp4" --transcript "transcript.srt" --detect --refine --select --vertical
```

### 2. Select fewer clips and require a higher score

```bash
python main.py --video "source.mp4" --transcript "transcript.srt" --detect --refine --select --clips 3 --min-score 75
```

This only changes the selection for this run. It does not edit the configuration file.

### 3. Render only the top-ranked clip

```bash
python main.py --video "source.mp4" --cut --rank 1
```

For a vertical version:

```bash
python main.py --video "source.mp4" --vertical --rank 1
```

These examples expect a saved selection file for the same video. Run detection/refinement/selection first if one does not exist.

### 4. Run detection once, then render later

First create and save the selection:

```bash
python main.py --video "source.mp4" --transcript "transcript.srt" --detect --refine --select
```

Then render the saved selection whenever needed:

```bash
python main.py --video "source.mp4" --vertical
```

### 5. Use a separate configuration file

```bash
python main.py --write-default-config --config "configs/local.json"
python main.py --config "configs/local.json" --check
python main.py --config "configs/local.json" --video "source.mp4" --transcript "transcript.srt" --detect --refine --select --vertical
```

### 6. Refine a specific candidate JSON file

```bash
python main.py --video "source.mp4" --transcript "transcript.srt" --refine --candidates "data/candidates/1/candidates.json"
```

The candidate file must be in the JSON format produced by CLIPPER's detection stage.

---

## Transcript formats

The transcript must contain timestamps. CLIPPER supports three formats and attempts to detect the format automatically.

### SRT

```srt
1
00:00:01,000 --> 00:00:04,000
This is the first spoken sentence.

2
00:00:04,200 --> 00:00:07,500
This is the next sentence.
```

### WebVTT

```vtt
WEBVTT

00:00:01.000 --> 00:00:04.000
This is the first spoken sentence.

00:00:04.200 --> 00:00:07.500
This is the next sentence.
```

### Timestamped plain text

```text
[00:00:01] This is the first spoken sentence.
[00:00:04] This is the next sentence.
[00:00:08 - 00:00:12] This line has an explicit end time.
```

A timestamp can also appear on a line by itself, with the spoken text on the following line or lines.

### Transcript quality tips

- Use a transcript from the exact same source video.
- Make sure timestamps refer to the beginning of the video, not to a separately trimmed segment, unless the video is trimmed by the same amount.
- Prefer accurate word-level or short-cue timing when available. Broad, inaccurate timestamps make boundary refinement less precise.
- Remove unrelated headers, notes, or commentary that are not part of the spoken content.
- Check that the transcript covers the entire video. CLIPPER warns when the transcript appears to end far earlier than the video.
- If you have a transcript but it is not timestamped, add timestamps before using it. Untimed paragraphs are not enough for this pipeline.

The parser normalizes caption text, collapses some repeated rolling-caption lines, repairs missing end times where possible, removes duplicate/empty segments, and trims overlaps. It also warns about malformed or out-of-range cues.

---

## Configuration

Most tuning belongs in `config.json`. The application uses dataclass-based configuration sections, validates values on load, and rejects unknown setting names. Missing sections and fields use defaults.

### Main configuration sections

| Section | Purpose | Selected defaults |
|---|---|---|
| `ai` | Provider, model, API endpoint, retry behavior, and transcript chunking. | Ollama; `llama3.1:8b`; temperature `0.2`; chunk size `12000` characters; overlap `1500`; up to `5` candidates per chunk. |
| `durations` | Allowed clip lengths. | Minimum `20s`; preferred maximum `180s`; absolute maximum `200s`. |
| `selection` | Number of clips, minimum score, and overlap handling. | `5` clips; minimum score `60`; overlap threshold `0.5`; merging enabled. |
| `scoring_weights` | Relative importance of each AI-rated quality dimension. | Interestingness `0.30`, hook `0.20`, context `0.20`, emotional impact `0.10`, standalone quality `0.15`, relevance `0.05`. |
| `vertical` | 9:16 output dimensions and background/cropping behavior. | `1080x1920`; crop mode `auto`; blur strength `30`; centered foreground. |
| `subtitles` | Burned-in subtitle style and layout (used by `--subtitles`). | Arial bold, 64px, white text, black outline, gold word highlight, lower-third position, 4 words per line, 2 lines. |
| `export` | Video/audio codec and encoding quality. | H.264 (`libx264`), AAC, CRF `18`, preset `medium`, 30 FPS, 192k audio. |
| `downloads` | URL-download resolution, retries, cookies, and cache reuse. | Up to 1080p; MP4 merge; 3 retries; reuse existing downloads. |
| `boundaries` | How far refinement searches for natural boundaries and how much padding to add. | Pause threshold `0.7s`; up to `15s` backward search; `20s` forward extension; `0.2s` lead-in and `0.4s` tail padding, then `1.0s` trimmed off the end (`boundaries.end_trim_seconds`) because caption end times run late and the next words would otherwise leak in. Set it to `0` to turn the trim off. A clip also never runs past the start of the next caption, even when auto-captions overlap. |
| `paths` | Data, temporary, log, and output directories. | `output_clips/`, `temp/`, `data/`, and `logs/`. |

### Selection scoring

The AI rates six dimensions from 0 to 100:

| Dimension | Default weight | What it represents |
|---|---:|---|
| Interestingness | 30% | How compelling or worthwhile the moment is. |
| Hook strength | 20% | How well the opening captures attention. |
| Context completeness | 20% | Whether the clip makes sense without the rest of the video. |
| Emotional impact | 10% | The emotional force of the moment. |
| Standalone quality | 15% | Whether the clip works as an independent short. |
| Relevance | 5% | How relevant the moment is to the overall subject. |

Python calculates the weighted score. The weights are normalized automatically, so they do not have to add up to exactly 1. A clip must meet `selection.min_score` to be eligible. Overlap handling runs before the final selection.

### Change a setting

1. Open `config.json`.
2. Find the relevant section.
3. Change only the setting you need.
4. Save the file and run `--check` again.

Example: use a stricter selection threshold and choose three clips by default:

```json
{
  "selection": {
    "num_clips": 3,
    "min_score": 75.0
  }
}
```

This is a partial example of the section, not a complete replacement for the entire generated configuration. Preserve the other sections in your actual file.

### Environment-variable overrides

The following environment variables can override selected configuration values:

| Environment variable | Overrides |
|---|---|
| `SHORTS_AI_PROVIDER` | `ai.provider` |
| `SHORTS_AI_MODEL` | `ai.model` |
| `SHORTS_AI_BASE_URL` | `ai.base_url` |
| `SHORTS_OUTPUT_DIR` | `paths.output_dir` |

The API key itself is read from the environment variable named by the provider preset or by `ai.api_key_env`. It is not written into `config.json`.

---

## Vertical video formatting

The default vertical output is **1080 × 1920 (9:16)**. The renderer does not stretch or squash the source video and is designed to fill the full target frame without black bars.

The `vertical.crop_mode` setting supports three modes:

| Mode | Behavior | Best suited to |
|---|---|---|
| `auto` | Chooses center cropping for sources already close to vertical; otherwise uses a blurred background. | Recommended default for mixed sources. |
| `center_crop` | Scales the source to cover the 9:16 frame, then crops the excess from the center. | Sources where losing the left/right edges is acceptable. |
| `blurred_background` | Uses a proportionally scaled foreground video over an enlarged, blurred copy that fills the background. | Landscape or square footage where preserving the full original image matters. |

Useful settings in `vertical`:

- `width` and `height`: even-numbered output dimensions in a 9:16 ratio.
- `foreground_scale`: size of the original video inside the vertical frame when using a blurred background.
- `background_blur`: blur strength from 0 to 100.
- `background_scale`: additional enlargement of the background fill, from 1.0 to 3.0.
- `foreground_position`: `center`, `top`, or `bottom`.
- `foreground_offset_px`: vertical adjustment in pixels.

**Tip:** Start with `auto`. Use `blurred_background` when the full horizontal frame is important. Use `center_crop` only when the subject remains visible after the side crop.

---

## Burned-in subtitles

`--subtitles` renders each selected clip as a 1080 × 1920 video with subtitles permanently drawn on it. Cutting, vertical formatting and subtitles happen in **one FFmpeg encode**, so the video is not re-compressed repeatedly.

```bash
python main.py --video "source.mp4" --transcript "transcript.srt" --subtitles
python main.py --video "source.mp4" --transcript "transcript.srt" --subtitles --rank 1
```

How it works:

- **Timing.** Transcript segments inside the clip are shifted so the clip starts at 0:00 and are clamped to the clip's length. A segment that only partly overlaps the clip contributes just the words actually heard.
- **Word timing is estimated.** A transcript only has start and end times per segment, so time inside a segment is shared between its words by length. Segment timing is exact; the word highlight is an estimate.
- **Phrasing.** Text is split into short cues of at most `max_words_per_line` words per line and `max_lines` lines, at sentence ends first. Lines are also kept narrow enough for the frame, and a single very long word is shrunk to fit.
- **Sound descriptions.** Tags such as `[Music]`, `[Applause]` and `[Laughter]` (and music-note symbols) are removed from the burned-in subtitles only. The AI still receives the full transcript with them. Text in round brackets is left alone. Set `subtitles.remove_sound_cues` to `false` to show them.
- **Wording.** Apart from that, the transcript's text is used as written. Setting `subtitles.correct_text` to `true` applies only a tiny clean-up (standalone "i" becomes "I", an immediately repeated word is shown once).
- **Placement.** Subtitles sit in the lower-middle area, above the bottom region covered by platform interface elements (`bottom_margin_px`, default 420 of 1920 px).

Settings in `subtitles`:

| Setting | Meaning |
|---|---|
| `font`, `font_size`, `bold` | Font (must be installed on your system), size in output pixels, bold on/off. |
| `text_color`, `outline_color`, `highlight_color` | `#RRGGBB` colors. The highlight color marks the word being spoken. |
| `outline_width` | Outline thickness in pixels. |
| `position` | `lower_third`, `middle` or `top`. |
| `bottom_margin_px`, `top_margin_px`, `side_margin_px` | Distance from the bottom edge, top edge (when `position` is `top`), and the left/right edges. |
| `max_words_per_line`, `max_lines` | Size of each subtitle cue. |
| `word_highlight` | Highlight each word as it is spoken (`true`) or show whole cues (`false`). |
| `correct_text` | Opt-in light text clean-up (see above). |
| `remove_sound_cues` | Leave `[Music]`-style tags out of the burned-in text (default `true`). The AI analysis is not affected. |

Each clip's generated `.ass` file is kept right beside its video (same name, same folder, e.g. `temp/subtitled/<video>/rank01_0125-0310.ass`) so you can inspect it or open it in a subtitle editor. A clip whose time range has no transcript text fails with a clear message, and the other clips are still rendered.

---

## Saved data and output locations

Every source video has its own folder, and the folder has the same name under every working directory:

- A video from YouTube is named by its **YouTube video ID**, for example `dQw4w9WgXcQ`.
- Any other video (a local file, or a site that has no YouTube ID) gets the next free number: `1`, `2`, `3`, and so on.

Numbers are remembered in `data/source_registry.json`, so the same local video (recognised by file name and size, wherever it is stored) always uses the same folder. The registry also records each video's name, so you can tell what folder `3` is.

The default directory settings are:

| Path | Purpose |
|---|---|
| `data/` | Persistent working data and downloaded source videos. |
| `data/source_videos/<video>/` | Downloaded source video and its metadata (YouTube videos only; local files stay where they are). |
| `data/candidates/<video>/` | Saved `candidates.json`, `refined.json` and `selected.json` for that video. |
| `data/source_registry.json` | Which number belongs to which non-YouTube video. |
| `temp/cuts/<video>/` | Cut clips at the source frame size. |
| `temp/vertical/<video>/` | 9:16 vertical renders (no subtitles). |
| `temp/subtitled/<video>/` | 9:16 vertical renders with burned-in subtitles, each next to its generated `.ass` file. |
| `output_clips/<video>/` | **Final exported clips**, named `01_<title>.mp4`, plus optional `.txt` metadata. |
| `output_clips/clips_database.csv` | The clip database (see below). Lives in `paths.output_dir`. |
| `logs/` | Application log files. |

For example, after processing one YouTube video and one local file:

```
data/
  source_registry.json
  source_videos/dQw4w9WgXcQ/youtube_dQw4w9WgXcQ.mp4
  candidates/dQw4w9WgXcQ/candidates.json  refined.json  selected.json
  candidates/1/candidates.json  refined.json  selected.json
temp/
  subtitled/dQw4w9WgXcQ/rank01_0125-0310.mp4  rank01_0125-0310.ass
  subtitled/1/rank02_0410-0555.mp4  rank02_0410-0555.ass
```

Files left by earlier versions (downloads directly in `data/source_videos/`, and flat `data/candidates/<name>_candidates.json` files) are moved into the new per-video folder automatically the next time that video is processed.

If you run with only `--transcript` (no `--video`), the transcript file is numbered the same way. Later runs with `--video` use the video's own folder, so pass the same `--video` to every step of one workflow.

The data files are written as JSON and include source metadata and a creation timestamp. They are saved atomically: CLIPPER writes a temporary file and replaces the destination only after the write succeeds.

The current `--cut`, `--vertical` and `--subtitles` pipeline steps write to `temp/cuts/<video>/`, `temp/vertical/<video>/` and `temp/subtitled/<video>/` respectively. Check those folders after rendering. The configured `paths.output_dir` exists in the configuration model, but the CLI rendering steps documented here use the temporary subfolders above.

---

## Clip database (CSV)

Every clip that `--cut`, `--vertical` or `--subtitles` renders gets one row in `clips_database.csv`, stored in the output folder (`paths.output_dir`, default `output_clips/`).

The row is written **before** the clip starts rendering (status `processing`) and updated when it finishes (`exported`) or fails (`failed`, with the error text). If the program crashes, the file still shows what was done and what was in progress. Updates replace the clip's row (found by `clip_id`); they never create duplicates.

| Column | Meaning |
|---|---|
| `clip_id` | Stable ID: `<video folder>_<cut/vertical/subtitled>_<start>-<end>`, built from the final times (not the rank). |
| `source_folder`, `source_name`, `source_url` | Which video the clip came from (URL is empty for local files). |
| `render_type` | `cut`, `vertical` or `subtitled`. |
| `rank`, `title` | Position in the selection and the AI's title. |
| `original_start`, `original_end` | The AI's suggested times (seconds). |
| `final_start`, `final_end`, `duration` | The boundary-optimized times used for cutting. |
| `actual_duration` | Length measured on the exported file. |
| `overall_score` and `score_<component>` | The final 0-100 score and the six components behind it. |
| `output_filename`, `output_path` | The rendered file. |
| `export_status`, `error_message` | `processing`, `exported` or `failed`, and why. |
| `created_at`, `updated_at` | UTC timestamps. |

Show it any time with:

```bash
python main.py --show-csv
```

**Windows tip:** Excel locks a CSV it has open. If that happens, rendering carries on and CLIPPER logs a warning that the database was not updated; close the file in Excel and re-run the step to record the clips.

---

## Exporting, resuming and cleanup

`--subtitles` now finishes the job: each clip is rendered into `temp/subtitled/<video>/`, then copied to `output_clips/<video>/` as `01_<title>.mp4` (rank and a Windows-safe title). The copy is verified before anything is deleted.

- **Resume:** run the same command again after a crash or a Ctrl+C. Clips the database marks `exported` whose file still exists are skipped. Clips marked `failed` or left `processing` are rendered again automatically. If you delete an exported file, that clip is rendered again too.
- **No wasted rendering:** if the clip's final file (`output_clips/<video>/01_<title>.mp4`) already exists, CLIPPER does not render it again, even if the database has no row for it; the database is updated to match and any leftover temp files for it are deleted. Use `--overwrite` to re-render and replace it instead.
- **Temp cleanup:** as soon as a copy is verified, the temp video and its `.ass` file are deleted (and the temp folder if it is empty) (`paths.cleanup_temp`, on by default; set it to `false` to keep them). The CSV, metadata and `data/` files are never deleted.
- **Failures:** one failed clip never stops the others; the exit code is 7 if any clip failed.
- **Metadata:** `--metadata` writes `01_<title>.txt` (title up to 100 characters, description from the AI's reason, hashtags). It uses no AI requests.

---

## Logging and privacy

- Logs are written to `logs/intelligent_shorts.log` by default.
- File logging rotates at approximately 2 MB and keeps up to three backups.
- `--verbose` increases console logging to DEBUG level; the log file already records DEBUG messages.
- The logging filter attempts to redact values of environment variables whose names contain `KEY`, `TOKEN`, or `SECRET` when those values are at least eight characters long.
- API-key values are not stored in `config.json` and are read from the environment when a request is made.
- The transcript text is sent to the AI provider you configure. Review that provider's data-handling policy before sending private or sensitive transcripts.
- For URL input, the downloader fetches the source video to the local cache. For local-file input, video processing is performed from the local file.

Keep API keys, `.env` files, browser-cookie files, private transcripts, and downloaded media out of version control. The logging redaction is a safeguard, not a substitute for keeping secrets out of logs and commits.

Only download and process videos you own or have permission to use, and follow the source platform's terms and applicable copyright rules.

---

## Troubleshooting

| Problem | Likely cause | What to do |
|---|---|---|
| `ffmpeg was not found on PATH` | FFmpeg is missing or not on `PATH`. | Install FFmpeg, add its `bin` directory to `PATH`, open a new terminal, then run `python main.py --check`. |
| `ffprobe was not found on PATH` | FFprobe is missing or not on `PATH`. | Install the FFmpeg package/build that includes both `ffmpeg` and `ffprobe`. |
| Subtitle/ASS filter check fails | The FFmpeg build lacks libass support. | Install a full FFmpeg build that includes the `subtitles` or `ass` filter. |
| AI provider needs an API key | The configured provider requires a key and its environment variable is empty. | Set the correct environment variable, then run `--test-ai`. |
| AI request times out | The local model is slow, the server is unavailable, or the timeout is too low. | Confirm the model server is running; increase `ai.request_timeout_seconds` if appropriate. |
| HTTP 429 or temporary provider errors | Rate limiting or temporary service trouble. | Increase `ai.min_seconds_between_requests`, check provider limits, and allow retries/backoff. |
| Model reply cannot be parsed | The model did not return the expected structured suggestions. | Try a more capable/instruction-following model, keep JSON mode off for incompatible servers, or add a fallback model. |
| No clips reach the score threshold | Scores are below `selection.min_score`. | Inspect the candidate/refined results and try a lower `--min-score`. |
| No candidates or no transcript segments | The transcript is empty, malformed, untimed, or in the wrong format. | Check timestamps and ensure the file is SRT, VTT, or timestamped text. |
| Transcript/video timing does not match | The transcript belongs to a different cut or has an offset. | Use the transcript for the exact source file or correct its timestamps before analysis. |
| Saved candidate/refined/selection file not found | The previous stage was not run, or the video resolves to a different per-video folder (or the config data directory differs). | Run the preceding stage first and use the same video input and config path. |
| Download fails for a restricted video | The source may require an authenticated session. | If you are authorized to access it, configure `downloads.cookies_file` with a valid cookies file and protect that file. |
| URL is rejected as unsupported | The URL does not match a currently registered downloader platform. | Use a supported YouTube URL or a local video file. |
| Render fails for one clip | The source range, codec, file, or FFmpeg operation failed. | Run with `--verbose`, inspect the log, and try the affected clip with `--rank N`. |

Useful diagnostic commands:

```bash
python main.py --check
python main.py --show-config
python main.py --test-ai
python main.py --verbose --video "source.mp4" --transcript "transcript.srt" --detect --refine --select
```

---

## Usage tips

1. **Start with one source video.** Confirm that the transcript aligns before processing a long recording.
2. **Use the exact same video input for later stages.** Saved intermediate files live in a folder named after the video (its YouTube ID, or a number for other videos). Changing the file name or size, or using a transcript-only run, can make later saved results harder to locate.
3. **Keep detection separate when experimenting.** Once candidates are saved, you can adjust refinement and selection settings without making another AI request.
4. **Do not set the score threshold too high at first.** Inspect the ranking, then increase `--min-score` after seeing how the model scores your material.
5. **Use `--clips` to test quickly.** Render one or two clips before processing the full selection.
6. **Prefer a capable model for transcript analysis.** The AI must identify self-contained moments and return precise structured timestamps and ratings.
7. **Tune transcript chunking carefully.** Very large chunks can exceed a model's context limit; very small chunks can remove context. The overlap helps preserve moments near chunk boundaries.
8. **Keep a backup of `config.json`.** It contains your tuning choices, even though it should not contain API-key values.
9. **Use a local model for private transcripts when appropriate.** With Ollama or LM Studio, transcript processing can stay on your machine, provided the local server/model is truly local.
10. **Inspect vertical framing before batch rendering.** Landscape footage may need blurred background rather than center crop to keep important content visible.
11. **Use `--rank 1` for a quick render test.** It renders only the highest-ranked saved selection.
12. **Check the logs after partial failures.** The renderer can report successful clips even when another selected clip fails.

---

## Running tests

Install the requirements, then run:

```bash
python -m pytest
```

The tests cover configuration validation and serialization, provider presets, downloader URL validation and caching, and other processing/analysis components. Test coverage may evolve as the project changes.

---

## Project structure

The source is organized by responsibility rather than putting the whole workflow in one file. The main entry point coordinates the work; focused modules implement each stage.

| Area / file | Responsibility |
|---|---|
| `main.py` | CLI argument parsing, validation of flag combinations, configuration loading, and pipeline orchestration. |
| `config.py` | Dataclass-based settings, provider presets, environment overrides, and configuration validation. |
| `pipeline_steps.py` | Coordinates detection, refinement, selection, cutting, vertical rendering, subtitled rendering, clip-database tracking, and saved-result loading. |
| `dependency_checker.py` | Checks Python version, packages, FFmpeg/FFprobe, subtitle-filter support, and AI setup. |
| `logging_setup.py` | Console/file logging, log rotation, and secret-value redaction. |
| `input/` | Local video loading, URL downloads, metadata probing, transcript parsing, and transcript validation. |
| `analysis/` | Transcript chunking, AI highlight detection, candidate validation/storage, clip scoring, and selection. |
| `optimization/` | Clip boundary refinement, duration checks, overlap handling, and refined-result storage. |
| `processing/` | FFmpeg cutting, vertical formatting, subtitle generation (`subtitle_renderer.py`), encoding, progress display, and processing errors. |
| `output/` | Export and database: `file_manager.py` (copy to output folder, cleanup, resume check), `metadata_generator.py`,  `csv_manager.py` (crash-safe CSV), `clip_record_builder.py` (clip to row), `render_tracker.py` (status updates during a batch), `csv_report.py` (console table), `output_errors.py`. |
| `tests/` | Automated tests for core behavior. |

When adding a new feature, try to keep CLI parsing in `main.py`, workflow orchestration in `pipeline_steps.py`, configuration in `config.py`, and the actual implementation in the relevant package. This keeps each module focused and makes the pipeline easier to test.

---

## Current limitations

- A timestamped transcript must be supplied; automatic speech recognition/transcription is not part of the current CLI workflow.
- Highlight detection is transcript-based. It does not inspect frames to identify visual events, faces, scene changes, or on-screen text.
- The downloader currently registers YouTube URL handling; other platforms need their own downloader handler and validation support.
- Subtitles come from the transcript you supply; CLIPPER does not transcribe audio. Word highlighting uses estimated word times (see *Burned-in subtitles*).
- On Windows, the subtitle font must be installed (Arial is by default). If a configured font is missing, FFmpeg substitutes another one.
- The vertical formatter offers `auto`, `center_crop`, and `blurred_background`; it is not a subject-tracking or face-tracking cropper.
- AI suggestions and scores are model judgments. Review the selected moments before publishing.

---

## Repository

[GitHub: Tritium14/CLIPPER](https://github.com/Tritium14/CLIPPER)
