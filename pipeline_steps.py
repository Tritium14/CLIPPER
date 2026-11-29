"""The individual pipeline steps, each returning a process exit code (0 = success).

main.py decides which steps run and in what order; the work happens here and in
the analysis, optimization, and processing modules.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from analysis.analysis_errors import CandidateStoreError, HighlightDetectionError, LLMError
from analysis.candidate_report import format_candidate_table
from analysis.candidate_store import candidate_file_path, load_candidates, save_candidates
from analysis.clip_models import ClipCandidate
from analysis.clip_scorer import ScoredClip, score_clips
from analysis.clip_selector import select_clips
from analysis.highlight_detector import detect_highlights
from analysis.llm_client import LLMClient
from analysis.selection_report import format_overlap_decisions, format_ranking
from analysis.selection_store import load_selection, save_selection, selection_file_path
from config import AppConfig
from input.transcript_models import Transcript
from input.video_probe import VideoInfo
from optimization.boundary_report import format_refined_table, format_rejected
from optimization.clip_boundary_optimizer import optimize_boundaries
from optimization.optimization_errors import RefinedClipStoreError
from optimization.overlap_optimizer import resolve_overlaps
from optimization.refined_clip import RefinedClip
from optimization.refined_clip_store import load_refined_clips, refined_file_path, save_refined_clips
from processing.processing_errors import VideoCutError
from processing.output_layout import render_dir
from processing.progress_display import RenderProgress
from processing.subtitle_renderer import create_subtitle_file
from processing.vertical_cropper import render_vertical_clip
from processing.video_cutter import CutResult, cut_clip, cut_filename

logger = logging.getLogger("intelligent_shorts.pipeline")


def run_ai_test(config: AppConfig) -> int:
    """Send a small request to the AI provider to confirm the setup works."""
    client = LLMClient(config.ai)
    print(f"Testing {config.ai.provider} with model '{config.ai.resolved_model()}'...")
    try:
        reply = client.chat("You are a connection test.", "Reply with the single word: ok")
    except LLMError as exc:
        logger.error("%s", exc)
        return 5
    print(f"AI provider is working. The model replied: {reply[:200]}")
    return 0


def run_detection(
    config: AppConfig, transcript: Transcript, source_name: str, folder: str
) -> Tuple[int, List[ClipCandidate]]:
    """Find highlight candidates with the AI, print them, and save them."""
    try:
        result = detect_highlights(transcript, config, source_name=source_name)
    except HighlightDetectionError as exc:
        logger.error("%s", exc)
        return 5, []

    print()
    print(
        f"AI found {len(result.candidates)} candidate(s) from {result.chunks_total} part(s) "
        f"({result.chunks_failed} failed, {result.rejected_count} suggestion(s) rejected as invalid)."
    )
    for warning in result.warnings:
        print(f"  Warning: {warning}")
    if not result.candidates:
        return 0, []

    print(format_candidate_table(result.candidates))
    path = candidate_file_path(config.paths.data_dir_path, folder)
    try:
        save_candidates(path, result.candidates, source_name)
    except CandidateStoreError as exc:
        logger.error("%s", exc)
        return 6, result.candidates
    print(f"\nSaved candidates to: {path}")
    return 0, result.candidates


def load_saved_candidates(
    override: Optional[str], config: AppConfig, folder: str
) -> Tuple[int, List[ClipCandidate]]:
    """Load candidates saved by an earlier detection run."""
    path = Path(override.strip().strip('"')) if override else candidate_file_path(
        config.paths.data_dir_path, folder
    )
    try:
        candidates, _ = load_candidates(path)
    except CandidateStoreError as exc:
        logger.error("%s Run with --detect first, or pass --candidates PATH.", exc)
        return 6, []
    print(f"\nLoaded {len(candidates)} candidate(s) from {path}")
    return 0, candidates


def run_refinement(
    config: AppConfig,
    transcript: Transcript,
    candidates: List[ClipCandidate],
    source_name: str,
    folder: str,
) -> Tuple[int, List[RefinedClip]]:
    """Snap candidates to sentence boundaries, enforce durations, print, and save."""
    if not candidates:
        print("\nNo candidates to refine.")
        return 0, []

    result = optimize_boundaries(candidates, transcript, config)
    print()
    print(f"Boundary optimization kept {len(result.clips)} clip(s) and rejected {len(result.rejected)}.")
    for warning in result.warnings:
        print(f"  Warning: {warning}")
    if result.clips:
        print(format_refined_table(result.clips))
    if result.rejected:
        print()
        print(format_rejected(result.rejected))
    if not result.clips:
        return 0, []

    path = refined_file_path(config.paths.data_dir_path, folder)
    try:
        save_refined_clips(path, result.clips, source_name)
    except RefinedClipStoreError as exc:
        logger.error("%s", exc)
        return 6, result.clips
    print(f"\nSaved refined clips to: {path}")
    return 0, result.clips


def load_saved_refined(config: AppConfig, folder: str) -> Tuple[int, List[RefinedClip]]:
    """Load refined clips saved by an earlier --refine run."""
    path = refined_file_path(config.paths.data_dir_path, folder)
    try:
        clips, _ = load_refined_clips(path)
    except RefinedClipStoreError as exc:
        logger.error("%s Run with --refine first.", exc)
        return 6, []
    print(f"\nLoaded {len(clips)} refined clip(s) from {path}")
    return 0, clips


def run_selection(
    config: AppConfig, refined: List[RefinedClip], source_name: str, folder: str
) -> Tuple[int, List[ScoredClip]]:
    """Score clips, resolve overlaps, select the best, print, and save.

    Returns (exit code, selected clips). Since Stage 7 this returns the selection
    as well as the exit code, so a following --cut can use it directly.
    """
    if not refined:
        print("\nNo clips to select.")
        return 0, []

    scored = score_clips(refined, config.scoring_weights)
    overlap = resolve_overlaps(scored, config)
    result = select_clips(overlap.clips, config.selection)

    print()
    print(
        f"Scored {len(scored)} clip(s); {len(overlap.decisions)} overlap decision(s); "
        f"{len(result.below_min_score)} below the minimum score of {config.selection.min_score:.0f}; "
        f"{len(result.over_limit)} left out by the limit of {config.selection.num_clips}."
    )
    if overlap.decisions:
        print(format_overlap_decisions(overlap.decisions))
    if not result.selected:
        print("\nNo clip reached the minimum score. Lower it with --min-score.")
        return 0, []

    print()
    print(format_ranking(result.selected))
    path = selection_file_path(config.paths.data_dir_path, folder)
    try:
        save_selection(path, result.selected, source_name)
    except CandidateStoreError as exc:
        logger.error("%s", exc)
        return 6, result.selected
    print(f"\nSaved {len(result.selected)} selected clip(s) to: {path}")
    return 0, result.selected


def load_saved_selection(config: AppConfig, folder: str) -> Tuple[int, List[ScoredClip]]:
    """Load the clips saved by an earlier --select run."""
    path = selection_file_path(config.paths.data_dir_path, folder)
    try:
        selected, _ = load_selection(path)
    except CandidateStoreError as exc:
        logger.error("%s Run with --select first.", exc)
        return 6, []
    print(f"\nLoaded {len(selected)} selected clip(s) from {path}")
    return 0, selected


RenderFunction = Callable[[ScoredClip, Path, RenderProgress], CutResult]


def _render_selected(
    config: AppConfig,
    selected: List[ScoredClip],
    folder: str,
    rank: Optional[int],
    out_dir: Path,
    heading: str,
    tag: str,
    render: RenderFunction,
) -> int:
    """Render each selected clip (or only the one with the given rank) with an ETA line.

    A clip that fails is reported and skipped; the others are still rendered. Returns
    0 if every requested clip was rendered, 7 if none could be requested or any failed.
    """
    if rank is not None:
        selected = [item for item in selected if item.rank == rank]
        if not selected:
            logger.error("No selected clip has rank %d.", rank)
            return 7
    if not selected:
        print(f"\nNo clips to {heading}.")
        return 0

    results: List[Tuple[ScoredClip, CutResult]] = []
    failures: List[Tuple[ScoredClip, str]] = []
    total = len(selected)
    print(f"\n{heading.capitalize()}: {total} clip(s) into {out_dir}")
    for position, item in enumerate(selected, start=1):
        clip = item.clip
        name = cut_filename("", item.rank, clip.start, clip.end, config.export.container, tag=tag)
        print(f"  [{position}/{total}] rank {item.rank}: {clip.start:.1f}-{clip.end:.1f}s -> {name}")
        bar = RenderProgress(f"rank {item.rank}")
        try:
            results.append((item, render(item, out_dir / name, bar)))
            bar.finish(True)
        except (VideoCutError, ValueError) as exc:  # DurationError is a ValueError
            bar.finish(False)
            logger.error("Rank %d failed: %s", item.rank, exc)
            failures.append((item, str(exc)))

    print()
    for item, result in results:
        audio = "audio ok" if result.has_audio else "no audio"
        size = f"{result.width}x{result.height}, " if result.width else ""
        print(
            f"  done  rank {item.rank}: {result.actual_duration:.1f}s ({size}{audio}, "
            f"{result.size_bytes / 1_048_576:.1f} MB) {result.path}"
        )
    for item, message in failures:
        print(f"  FAILED rank {item.rank}: {message.splitlines()[0]}")
    print(f"\nFinished {len(results)} of {total} clip(s).")
    return 0 if not failures else 7


def run_cutting(
    config: AppConfig,
    selected: List[ScoredClip],
    video_path: Path,
    video_info: VideoInfo,
    folder: str,
    rank: Optional[int] = None,
) -> int:
    """Stage 7: cut selected clips into temp/cuts/<folder>/ (one folder per source video)."""

    def render(item: ScoredClip, out_path: Path, bar: RenderProgress) -> CutResult:
        return cut_clip(
            video_path, item.clip.start, item.clip.end, out_path, config,
            source_info=video_info, progress=bar,
        )

    return _render_selected(
        config, selected, folder, rank, render_dir(config, "cuts", folder), "cut", "", render
    )


def run_vertical(
    config: AppConfig,
    selected: List[ScoredClip],
    video_path: Path,
    video_info: VideoInfo,
    folder: str,
    rank: Optional[int] = None,
) -> int:
    """Stage 8: cut and format selected clips into temp/vertical/<folder>/.

    The clip is cut from the original video and formatted in a single encode.
    """

    def render(item: ScoredClip, out_path: Path, bar: RenderProgress) -> CutResult:
        return render_vertical_clip(
            video_path, item.clip.start, item.clip.end, out_path, config,
            source_info=video_info, progress=bar,
        )

    return _render_selected(
        config, selected, folder, rank, render_dir(config, "vertical", folder), "format as vertical", "", render
    )


def run_subtitled(
    config: AppConfig,
    selected: List[ScoredClip],
    transcript: Transcript,
    video_path: Path,
    video_info: VideoInfo,
    folder: str,
    rank: Optional[int] = None,
) -> int:
    """Stage 9: cut, format 9:16, and burn in subtitles, all in one encode per clip.

    Clips go to temp/subtitled/<folder>/ (so the plain vertical clips from --vertical are
    not overwritten). Each clip's generated .ass file is kept right beside its video, with
    the same name, in that same folder. A clip whose range has no transcript text fails
    with a clear message and the others are still rendered.
    """

    def render(item: ScoredClip, out_path: Path, bar: RenderProgress) -> CutResult:
        subtitle_file = create_subtitle_file(
            transcript.segments, item.clip.start, item.clip.end,
            out_path.with_suffix(".ass"), config.subtitles,
            config.vertical.width, config.vertical.height,
        )
        return render_vertical_clip(
            video_path, item.clip.start, item.clip.end, out_path, config,
            source_info=video_info, progress=bar, subtitle_file=subtitle_file.path,
        )

    return _render_selected(
        config, selected, folder, rank, render_dir(config, "subtitled", folder),
        "render with burned-in subtitles", "", render,
    )
