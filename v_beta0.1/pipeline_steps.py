"""The individual pipeline steps, each returning a process exit code (0 = success).

main.py decides which steps run and in what order; the work happens here and in
the analysis, optimization, and processing modules.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

from analysis.analysis_errors import CandidateStoreError, HighlightDetectionError, LLMError
from analysis.candidate_report import format_candidate_table
from analysis.candidate_store import candidate_file_path, load_candidates, save_candidates
from analysis.clip_models import ClipCandidate
from analysis.clip_scorer import score_clips
from analysis.clip_selector import select_clips
from analysis.highlight_detector import detect_highlights
from analysis.llm_client import LLMClient
from analysis.selection_report import format_overlap_decisions, format_ranking
from analysis.selection_store import save_selection, selection_file_path
from config import AppConfig
from input.transcript_models import Transcript
from optimization.boundary_report import format_refined_table, format_rejected
from optimization.clip_boundary_optimizer import optimize_boundaries
from optimization.optimization_errors import RefinedClipStoreError
from optimization.overlap_optimizer import resolve_overlaps
from optimization.refined_clip import RefinedClip
from optimization.refined_clip_store import load_refined_clips, refined_file_path, save_refined_clips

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
    config: AppConfig, transcript: Transcript, source_name: str, stem: str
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
    path = candidate_file_path(config.paths.data_dir_path, stem)
    try:
        save_candidates(path, result.candidates, source_name)
    except CandidateStoreError as exc:
        logger.error("%s", exc)
        return 6, result.candidates
    print(f"\nSaved candidates to: {path}")
    return 0, result.candidates


def load_saved_candidates(
    override: Optional[str], config: AppConfig, stem: str
) -> Tuple[int, List[ClipCandidate]]:
    """Load candidates saved by an earlier detection run."""
    path = Path(override.strip().strip('"')) if override else candidate_file_path(
        config.paths.data_dir_path, stem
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
    stem: str,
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

    path = refined_file_path(config.paths.data_dir_path, stem)
    try:
        save_refined_clips(path, result.clips, source_name)
    except RefinedClipStoreError as exc:
        logger.error("%s", exc)
        return 6, result.clips
    print(f"\nSaved refined clips to: {path}")
    return 0, result.clips


def load_saved_refined(config: AppConfig, stem: str) -> Tuple[int, List[RefinedClip]]:
    """Load refined clips saved by an earlier --refine run."""
    path = refined_file_path(config.paths.data_dir_path, stem)
    try:
        clips, _ = load_refined_clips(path)
    except RefinedClipStoreError as exc:
        logger.error("%s Run with --refine first.", exc)
        return 6, []
    print(f"\nLoaded {len(clips)} refined clip(s) from {path}")
    return 0, clips


def run_selection(config: AppConfig, refined: List[RefinedClip], source_name: str, stem: str) -> int:
    """Score clips, resolve overlaps, select the best, print, and save."""
    if not refined:
        print("\nNo clips to select.")
        return 0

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
        return 0

    print()
    print(format_ranking(result.selected))
    path = selection_file_path(config.paths.data_dir_path, stem)
    try:
        save_selection(path, result.selected, source_name)
    except CandidateStoreError as exc:
        logger.error("%s", exc)
        return 6
    print(f"\nSaved {len(result.selected)} selected clip(s) to: {path}")
    return 0