"""Main matching orchestrator combining coarse and refinement stages."""

from typing import List, Optional

from ..reference.normalize import ReferenceModel
from ..piece.normalize import PieceObservation
from .coarse import CoarseMatcher
from .refine import RefineMatcher
from .scoring import MatchCandidate, compute_confidence, is_ambiguous, filter_by_piece_size
from ..config import config


class PieceMatcher:
    """Main matcher that orchestrates coarse and refinement stages."""

    def __init__(self):
        """Initialize matcher with coarse and refinement components."""
        self.coarse_matcher = CoarseMatcher(
            match_method=config.template_match_method,
            top_k=config.coarse_top_k
        )
        self.refine_matcher = RefineMatcher()

    def match(
        self,
        piece_observation: PieceObservation,
        reference_model: ReferenceModel,
        final_top_k: int = None,
        estimated_piece_size_pixels: Optional[float] = None
    ) -> List[MatchCandidate]:
        """Match piece to reference using two-stage approach.

        Args:
            piece_observation: Normalized piece observation with variants
            reference_model: Processed reference image
            final_top_k: Number of final results to return

        Returns:
            List of match candidates sorted by score (descending)
        """
        if final_top_k is None:
            final_top_k = config.final_top_k

        all_candidates = []

        # Try each rotation variant
        for variant in piece_observation.variants:
            # Stage 1: Coarse matching with template matching
            coarse_candidates = self.coarse_matcher.match(variant, reference_model)

            # Update rotation for each candidate
            for candidate in coarse_candidates:
                candidate.rotation_deg = variant.rotation_deg

            # Stage 2: Refine top candidates with ORB
            refine_count = min(len(coarse_candidates), config.refine_top_k)
            for candidate in coarse_candidates[:refine_count]:
                refined = self.refine_matcher.refine(variant, candidate, reference_model)
                if refined is not None:
                    # Refinement succeeded - use refined result
                    refined.rotation_deg = variant.rotation_deg
                    refined.method = "hybrid"
                    all_candidates.append(refined)
                else:
                    # Refinement failed - keep coarse result
                    all_candidates.append(candidate)

        # Sort all candidates by score
        all_candidates.sort(key=lambda c: c.score, reverse=True)

        # Filter by piece size if estimated size is provided
        if estimated_piece_size_pixels is not None:
            all_candidates = filter_by_piece_size(all_candidates, estimated_piece_size_pixels)

        # Compute confidence scores
        all_candidates = compute_confidence(all_candidates)

        # Return top-K
        return all_candidates[:final_top_k]

