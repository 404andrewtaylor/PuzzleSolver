"""Confidence scoring for match candidates."""

from typing import Literal
from dataclasses import dataclass
from ..util.logging import setup_logging

logger = setup_logging()


@dataclass
class MatchCandidate:
    """Represents a candidate match location."""

    bbox_ref: tuple  # (x, y, w, h) in reference coordinates
    score: float  # Match score (higher is better)
    rotation_deg: float  # Estimated rotation
    method: Literal["template", "orb", "hybrid"]  # Matching method used
    inliers: int = 0  # Number of inliers (for ORB refinement)
    confidence: float = 0.0  # Confidence score (0-1)
    debug: dict = None  # Additional debug information

    def __post_init__(self):
        """Initialize debug dict if None."""
        if self.debug is None:
            self.debug = {}


def compute_confidence(candidates: list[MatchCandidate]) -> list[MatchCandidate]:
    """Compute confidence scores for candidates.

    Args:
        candidates: List of match candidates (should be sorted by score descending)

    Returns:
        List of candidates with confidence scores updated
    """
    if not candidates:
        return candidates

    if len(candidates) == 1:
        candidates[0].confidence = 1.0
        return candidates

    # Normalize scores to [0, 1] range
    scores = [c.score for c in candidates]
    min_score = min(scores)
    max_score = max(scores)
    score_range = max_score - min_score

    if score_range == 0:
        # All scores are equal
        for candidate in candidates:
            candidate.confidence = 0.5  # Ambiguous
        return candidates

    # Normalize scores
    normalized_scores = [(s - min_score) / score_range for s in scores]

    # Compute confidence as gap between top-1 and top-2
    top1_score = normalized_scores[0]
    top2_score = normalized_scores[1] if len(normalized_scores) > 1 else top1_score

    confidence_gap = top1_score - top2_score

    # Boost confidence if ORB refinement succeeded (has inliers)
    for i, candidate in enumerate(candidates):
        base_confidence = normalized_scores[i]
        if candidate.inliers > 0:
            # Boost confidence based on inlier count
            inlier_boost = min(0.3, candidate.inliers / 50.0)  # Max 0.3 boost
            base_confidence += inlier_boost

        # Apply gap-based adjustment
        if i == 0:
            # Top candidate gets confidence based on gap
            candidate.confidence = max(0.0, min(1.0, base_confidence + confidence_gap * 0.5))
        else:
            candidate.confidence = max(0.0, min(1.0, base_confidence))

    return candidates


def is_ambiguous(candidates: list[MatchCandidate], threshold: float = 0.1) -> bool:
    """Check if matching result is ambiguous.

    Args:
        candidates: List of candidates (should have confidence scores)
        threshold: Confidence threshold below which result is ambiguous

    Returns:
        True if ambiguous, False otherwise
    """
    if not candidates:
        return True

    return candidates[0].confidence < threshold


def filter_by_piece_size(
    candidates: list[MatchCandidate],
    estimated_piece_size_pixels: float,
    tolerance: float = 1.0  # Increased tolerance - allow 0% to 200% of expected size
) -> list[MatchCandidate]:
    """Filter candidates by estimated piece size.

    Args:
        candidates: List of match candidates
        estimated_piece_size_pixels: Expected piece size in pixels (width or height)
        tolerance: Size tolerance factor (1.0 = allow 0% to 200% of expected size)

    Returns:
        Filtered list of candidates within size tolerance
    """
    if estimated_piece_size_pixels is None or estimated_piece_size_pixels <= 0:
        return candidates  # No filtering if size not set

    filtered = []
    min_size = estimated_piece_size_pixels * (1 - tolerance)  # Can be 0
    max_size = estimated_piece_size_pixels * (1 + tolerance)  # Up to 2x

    for candidate in candidates:
        x, y, w, h = candidate.bbox_ref
        # Check if bounding box size is reasonable
        avg_size = (w + h) / 2
        
        if min_size <= avg_size <= max_size:
            filtered.append(candidate)
        else:
            # Store size info in debug
            candidate.debug['filtered_by_size'] = True
            candidate.debug['bbox_size'] = avg_size
            candidate.debug['expected_size'] = estimated_piece_size_pixels

    # If filtering removed all candidates, return original list (better than nothing)
    if not filtered and candidates:
        logger.warning(f"Size filtering removed all candidates, returning all {len(candidates)} candidates")
        return candidates

    return filtered

