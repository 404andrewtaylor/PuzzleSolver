"""Coarse matching using multi-scale template matching."""

import cv2
import numpy as np
from typing import List

from ..reference.normalize import ReferenceModel
from ..piece.normalize import PieceVariant
from .scoring import MatchCandidate


class CoarseMatcher:
    """Performs coarse matching using template matching on gradient images."""

    def __init__(
        self,
        match_method: int = None,
        top_k: int = 30
    ):
        """Initialize coarse matcher.

        Args:
            match_method: OpenCV template matching method (default: TM_CCOEFF_NORMED)
            top_k: Number of top candidates to return
        """
        if match_method is None:
            match_method = cv2.TM_CCOEFF_NORMED
        self.match_method = match_method
        self.top_k = top_k

    def match(
        self,
        piece_variant: PieceVariant,
        reference_model: ReferenceModel
    ) -> List[MatchCandidate]:
        """Match piece variant against reference using template matching.

        Args:
            piece_variant: Normalized piece variant with gradient
            reference_model: Processed reference image

        Returns:
            List of top-K match candidates sorted by score (descending)
        """
        template = piece_variant.gradient
        template_h, template_w = template.shape

        all_candidates = []

        # Get pyramid scales from metadata or use default
        pyramid_scales = reference_model.metadata.get('pyramid_scales', [1.0, 0.5, 0.25])
        
        # Match against each scale in pyramid
        for scale_idx, (ref_gradient, scale) in enumerate(
            zip(reference_model.pyramid_gradient, pyramid_scales)
        ):
            # Skip if template is larger than reference at this scale
            ref_h, ref_w = ref_gradient.shape
            if template_h > ref_h or template_w > ref_w:
                continue

            # Perform template matching
            result = cv2.matchTemplate(ref_gradient, template, self.match_method)

            # Find local maxima
            # Use non-maximum suppression to avoid clustered detections
            candidates_at_scale = self._extract_candidates(
                result,
                template_w,
                template_h,
                scale,
                scale_idx
            )

            all_candidates.extend(candidates_at_scale)

        # Sort by score and take top-K
        all_candidates.sort(key=lambda c: c.score, reverse=True)

        # Non-maximum suppression: remove overlapping candidates
        filtered_candidates = self._non_max_suppression(all_candidates, overlap_threshold=0.5)

        return filtered_candidates[:self.top_k]

    def _extract_candidates(
        self,
        match_result: np.ndarray,
        template_w: int,
        template_h: int,
        scale: float,
        scale_idx: int
    ) -> List[MatchCandidate]:
        """Extract candidate locations from template matching result.

        Args:
            match_result: Template matching result map
            template_w: Template width
            template_h: Template height
            scale: Scale factor of this pyramid level
            scale_idx: Index in pyramid

        Returns:
            List of candidates at this scale
        """
        candidates = []

        # Find top matches (using threshold + local maxima)
        threshold = np.max(match_result) * 0.7  # Top 30% of max score

        # Find local maxima
        mask = match_result >= threshold
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            (mask * 255).astype(np.uint8),
            connectivity=8
        )

        for i in range(1, num_labels):  # Skip background (label 0)
            # Get centroid
            cx, cy = int(centroids[i][0]), int(centroids[i][1])

            # Get score at this location
            score = float(match_result[cy, cx])

            # Convert to reference coordinates (scale up)
            x_ref = int(cx / scale)
            y_ref = int(cy / scale)
            w_ref = int(template_w / scale)
            h_ref = int(template_h / scale)

            candidate = MatchCandidate(
                bbox_ref=(x_ref, y_ref, w_ref, h_ref),
                score=score,
                rotation_deg=0.0,  # Will be updated by variant
                method="template",
                debug={"scale": scale, "scale_idx": scale_idx, "match_x": cx, "match_y": cy}
            )
            candidates.append(candidate)

        return candidates

    def _non_max_suppression(
        self,
        candidates: list[MatchCandidate],
        overlap_threshold: float = 0.5
    ) -> List[MatchCandidate]:
        """Remove overlapping candidates using non-maximum suppression.

        Args:
            candidates: List of candidates (should be sorted by score)
            overlap_threshold: IoU threshold for suppression

        Returns:
            Filtered list of candidates
        """
        if not candidates:
            return []

        filtered = []
        used = set()

        for i, candidate in enumerate(candidates):
            if i in used:
                continue

            filtered.append(candidate)
            used.add(i)

            # Suppress overlapping candidates
            x1, y1, w1, h1 = candidate.bbox_ref
            area1 = w1 * h1

            for j in range(i + 1, len(candidates)):
                if j in used:
                    continue

                x2, y2, w2, h2 = candidates[j].bbox_ref
                area2 = w2 * h2

                # Compute intersection
                x_inter = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
                y_inter = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
                inter_area = x_inter * y_inter

                # Compute IoU
                union_area = area1 + area2 - inter_area
                if union_area > 0:
                    iou = inter_area / union_area
                    if iou > overlap_threshold:
                        used.add(j)

        return filtered

