"""Application entry point.

Parses command-line arguments and runs the pipeline steps in order. The work
itself is done by pipeline_steps.py and the modules it calls.

Usage:
    python main.py --write-default-config
    python main.py --check
    python main.py --show-config
    python main.py --test-ai
    python main.py --video "PATH_OR_URL"
    python main.py --transcript "transcript.txt"
    python main.py --video "PATH_OR_URL" --transcript "transcript.txt" --detect --refine --select
    python main.py --video "PATH_OR_URL" --transcript "transcript.txt" --select --clips 3 --min-score 70
    python main.py --video "PATH_OR_URL" --cut                 (cut the saved selection)
    python main.py --video "PATH_OR_URL" --cut --rank 1        (cut only the best clip)
    python main.py --video "PATH_OR_URL" --vertical            (cut + format 9:16, 1080x1920)
    python main.py --video "PATH_OR_URL" --transcript "transcript.srt" --subtitles
                                                               (cut + format 9:16 + burned-in subtitles)
    python main.py ... --subtitles --metadata                  (also write title/description files)
    python main.py ... --subtitles --no-export | --overwrite   (keep in temp / redo exported clips)
    python main.py --show-csv                                  (show the clip database)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

from analysis.clip_models import ClipCandidate
from config import AppConfig, ConfigError, load_config
from dependency_checker import all_required_ok, format_report, run_all_checks
from input.input_errors import TranscriptError, VideoInputError
from input.source_folders import local_folder_name
from input.transcript_models import Transcript
from input.transcript_parser import load_transcript
from input.video_source_resolver import resolve_video_source
from logging_setup import setup_logging
from analysis.clip_scorer import ScoredClip
from optimization.refined_clip import RefinedClip
from processing.output_layout import migrate_legacy_data
from pipeline_steps import (
    load_saved_candidates,
    load_saved_refined,
    load_saved_selection,
    run_ai_test,
    run_cutting,
    run_detection,
    run_refinement,
    run_selection,
    run_subtitled,
    run_vertical,
    show_clip_database,
)

logger = logging.getLogger("intelligent_shorts.main")

DEFAULT_CONFIG_PATH = "config.json"


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(prog="intelligent_shorts", description="AI-powered YouTube to Shorts converter.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help=f"Config file (default: {DEFAULT_CONFIG_PATH}).")
    parser.add_argument("--write-default-config", action="store_true", help="Write a default config file and exit.")
    parser.add_argument("--force", action="store_true", help="Allow --write-default-config to overwrite a file.")
    parser.add_argument("--check", action="store_true", help="Check packages, FFmpeg, and the AI provider setup.")
    parser.add_argument("--test-ai", action="store_true", help="Send a tiny test request to the AI provider.")
    parser.add_argument("--show-config", action="store_true", help="Print the effective configuration (no API keys).")
    parser.add_argument("--video", metavar="PATH_OR_URL", help="Load a local video or download a video URL.")
    parser.add_argument("--transcript", metavar="PATH", help="Parse a transcript file (SRT, VTT, or timestamped text).")
    parser.add_argument("--detect", action="store_true", help="Ask the AI for highlight candidates (needs --transcript).")
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Snap candidates to sentence boundaries and enforce durations (uses --detect results or the saved file).",
    )
    parser.add_argument("--candidates", metavar="PATH", help="Candidates file to use with --refine.")
    parser.add_argument(
        "--select",
        action="store_true",
        help="Score clips, remove overlaps, and pick the best (uses --refine results or the saved file).",
    )
    parser.add_argument("--clips", type=int, metavar="N", help="How many clips to select (overrides config).")
    parser.add_argument("--min-score", type=float, metavar="SCORE", help="Minimum clip score 0-100 (overrides config).")
    parser.add_argument(
        "--cut",
        action="store_true",
        help="Cut the selected clips from the video into the temp folder (needs --video; uses --select results or the saved file).",
    )
    parser.add_argument(
        "--vertical",
        action="store_true",
        help="Cut the selected clips and format them as 9:16 vertical video (needs --video; uses --select results or the saved file).",
    )
    parser.add_argument(
        "--subtitles",
        action="store_true",
        help=(
            "Cut, format as 9:16 and burn in subtitles from the transcript, in one encode "
            "(needs --video and --transcript; uses --select results or the saved file)."
        ),
    )
    parser.add_argument(
        "--rank", type=int, metavar="N", help="With --cut, --vertical or --subtitles: only the selected clip with this rank."
    )
    parser.add_argument(
        "--no-export", action="store_true", help="With --subtitles: leave clips in temp/ instead of copying them to the output folder."
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="With --subtitles: re-render clips already exported and replace existing output files."
    )
    parser.add_argument(
        "--metadata", action="store_true", help="With --subtitles: write a title/description/hashtags .txt next to each exported clip."
    )
    parser.add_argument(
        "--show-csv", action="store_true", help="Print the clip database (output folder, clips_database.csv) and exit."
    )
    parser.add_argument("--verbose", action="store_true", help="Show DEBUG-level log messages on the console.")
    return parser


def _write_default_config(path: Path, force: bool) -> int:
    if path.exists() and not force:
        print(f"Config file already exists: {path}\nUse --force to overwrite it.")
        return 1
    AppConfig().save(path)
    print(f"Default config written to: {path}")
    return 0


def _cut_selection(
    args: argparse.Namespace,
    config: AppConfig,
    resolved,
    folder: str,
    selected: Optional[List[ScoredClip]],
    transcript: Optional[Transcript] = None,
) -> int:
    """Run the cutting, vertical and/or subtitle step, loading the saved selection if none was just made."""
    if selected is None:
        code, selected = load_saved_selection(config, folder)
        if code != 0:
            return code
    source = {"source_name": resolved.source_name, "source_url": resolved.source_url}
    result = 0
    if args.cut:
        result = run_cutting(config, selected, resolved.path, resolved.info, folder, rank=args.rank, **source)
    if args.vertical:
        code = run_vertical(config, selected, resolved.path, resolved.info, folder, rank=args.rank, **source)
        result = result or code
    if args.subtitles:
        code = run_subtitled(
            config, selected, transcript, resolved.path, resolved.info, folder, rank=args.rank,
            export=not args.no_export,
            overwrite=args.overwrite or config.paths.overwrite_existing,
            metadata=args.metadata,
            **source,
        )
        result = result or code
    return result


def _source_folder_and_name(config: AppConfig, resolved, transcript: Transcript):
    """The per-video folder name and display name for this run.

    With a video, the folder comes from the video (YouTube ID, or a number). With only a
    transcript, the transcript file itself is numbered the same way. Files saved by older
    versions (flat names in data/candidates/) are moved into the folder the first time.
    """
    if resolved:
        folder, name, legacy_stem = resolved.folder, resolved.source_name, resolved.path.stem
    else:
        path = transcript.source_path or Path("transcript")
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        folder = local_folder_name(config.paths.data_dir_path, path, size)
        legacy_stem = path.stem
        name = legacy_stem
    migrate_legacy_data(config, legacy_stem, folder)
    return folder, name


def _run_pipeline(args: argparse.Namespace, config: AppConfig) -> int:
    """Load the inputs, then run the requested pipeline steps in order."""
    resolved = None
    if args.video:
        try:
            resolved = resolve_video_source(args.video, config)
        except VideoInputError as exc:
            logger.error("%s", exc)
            return 3
        print(resolved.describe())

    if not args.transcript:
        if args.cut or args.vertical:
            migrate_legacy_data(config, resolved.path.stem, resolved.folder)
            return _cut_selection(args, config, resolved, resolved.folder, None)
        return 0

    duration = resolved.info.duration_seconds if resolved else None
    try:
        transcript = load_transcript(args.transcript, video_duration=duration)
    except TranscriptError as exc:
        logger.error("%s", exc)
        return 4
    if resolved:
        print()
    print(transcript.summary())

    folder, name = _source_folder_and_name(config, resolved, transcript)

    candidates: List[ClipCandidate] = []
    refined: List[RefinedClip] = []
    selected: Optional[List[ScoredClip]] = None

    if args.detect:
        code, candidates = run_detection(config, transcript, name, folder)
        if code != 0:
            return code
    if args.refine:
        if not args.detect:
            code, candidates = load_saved_candidates(args.candidates, config, folder)
            if code != 0:
                return code
        code, refined = run_refinement(config, transcript, candidates, name, folder)
        if code != 0:
            return code
    if args.select:
        if not args.refine:
            code, refined = load_saved_refined(config, folder)
            if code != 0:
                return code
        code, selected = run_selection(config, refined, name, folder)
        if code != 0:
            return code
    if args.cut or args.vertical or args.subtitles:
        return _cut_selection(args, config, resolved, folder, selected, transcript)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """Run the application. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.detect or args.refine or args.select) and not args.transcript:
        parser.error("--detect, --refine, and --select need --transcript.")
    if (args.cut or args.vertical or args.subtitles) and not args.video:
        parser.error("--cut, --vertical and --subtitles need --video.")
    if args.subtitles and not args.transcript:
        parser.error("--subtitles needs --transcript (the subtitle text and timing come from it).")
    if (args.no_export or args.overwrite or args.metadata) and not args.subtitles:
        parser.error("--no-export, --overwrite and --metadata are only used with --subtitles.")
    if args.no_export and args.metadata:
        parser.error("--metadata needs the export step, so it cannot be combined with --no-export.")
    if args.rank is not None and not (args.cut or args.vertical or args.subtitles):
        parser.error("--rank is only used with --cut, --vertical or --subtitles.")
    config_path = Path(args.config)

    if args.write_default_config:
        return _write_default_config(config_path, args.force)

    try:
        config = load_config(config_path if config_path.exists() else None)
        if args.clips is not None:
            config.selection.num_clips = args.clips
        if args.min_score is not None:
            config.selection.min_score = args.min_score
        config.validate()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    config.paths.ensure_directories()
    setup_logging(log_dir=config.paths.log_dir_path, level=logging.DEBUG if args.verbose else logging.INFO)
    logger.debug("Loaded configuration from %s", config_path if config_path.exists() else "defaults")

    if args.show_config:
        print(json.dumps(config.to_dict(), indent=2))
        return 0
    if args.check:
        results = run_all_checks(config)
        print(format_report(results))
        return 0 if all_required_ok(results) else 1
    if args.test_ai:
        return run_ai_test(config)
    if args.show_csv:
        return show_clip_database(config)
    if args.video or args.transcript:
        return _run_pipeline(args, config)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())