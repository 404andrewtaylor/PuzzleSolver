"""Refinement matching using ORB features and RANSAC homography."""

import cv2
import numpy as np
from typing import Optional

from ..reference.normalize import ReferenceModel
from ..piece.normalize import PieceVariant
from .scoring import MatchCandidate
from ..config import config


class RefineMatcher:
    """Refines coarse matches using ORB features and geometric verification."""

    def __init__(
        self,
        max_features: int = None,
        lowe_ratio: float = None,
        ransac_threshold: float = None,
        min_inliers: int = None
    ):
        """Initialize refinement matcher.

        Args:
            max_features: Maximum ORB features to extract
            lowe_ratio: Lowe ratio test threshold
            ransac_threshold: RANSAC reprojection threshold
            min_inliers: Minimum inliers required for valid match
        """
        self.max_features = max_features or config.orb_max_features
        self.lowe_ratio = lowe_ratio or config.lowe_ratio_threshold
        self.ransac_threshold = ransac_threshold or config.ransac_threshold
        self.min_inliers = min_inliers or config.min_inliers

        # Initialize ORB detector
        self.orb = cv2.ORB_create(
            nfeatures=self.max_features,
            scaleFactor=config.orb_scale_factor,
            nlevels=config.orb_n_levels
        )

        # Initialize matcher (Brute Force for binary descriptors)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def refine(
        self,
        piece_variant: PieceVariant,
        candidate: MatchCandidate,
        reference_model: ReferenceModel
    ) -> Optional[MatchCandidate]:
        """Refine a coarse candidate using ORB features.

        Args:
            piece_variant: Normalized piece variant
            candidate: Coarse match candidate to refine
            reference_model: Processed reference image

        Returns:
            Refined candidate with updated score and inliers, or None if refinement fails
        """
        # Extract reference region with margin
        x, y, w, h = candidate.bbox_ref
        margin = int(max(w, h) * 0.2)  # 20% margin

        x_start = max(0, x - margin)
        y_start = max(0, y - margin)
        x_end = min(reference_model.ref_image.shape[1], x + w + margin)
        y_end = min(reference_model.ref_image.shape[0], y + h + margin)

        ref_region = reference_model.ref_gray[y_start:y_end, x_start:x_end]

        if ref_region.size == 0:
            return None

        # Extract ORB features from piece and reference region
        piece_gray = cv2.cvtColor(piece_variant.img, cv2.COLOR_BGR2GRAY) if len(piece_variant.img.shape) == 3 else piece_variant.img

        kp1, desc1 = self.orb.detectAndCompute(piece_gray, piece_variant.mask)
        kp2, desc2 = self.orb.detectAndCompute(ref_region, None)

        if desc1 is None or desc2 is None or len(desc1) < 4 or len(desc2) < 4:
            return None  # Not enough features

        # Match descriptors
        matches = self.matcher.knnMatch(desc1, desc2, k=2)

        # Apply Lowe ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.lowe_ratio * n.distance:
                    good_matches.append(m)

        if len(good_matches) < self.min_inliers:
            return None  # Not enough good matches

        # Extract matched points
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # Adjust dst_pts for reference region offset
        dst_pts[:, 0, 0] += x_start
        dst_pts[:, 0, 1] += y_start

        # Compute homography with RANSAC
        homography, mask = cv2.findHomography(
            src_pts,
            dst_pts,
            cv2.RANSAC,
            ransacReprojThreshold=self.ransac_threshold
        )

        if homography is None:
            return None

        # Count inliers
        inliers = np.sum(mask)
        if inliers < self.min_inliers:
            return None

        # Transform piece corners to reference coordinates
        h_piece, w_piece = piece_gray.shape
        piece_corners = np.float32([
            [0, 0],
            [w_piece, 0],
            [w_piece, h_piece],
            [0, h_piece]
        ]).reshape(-1, 1, 2)

        transformed_corners = cv2.perspectiveTransform(piece_corners, homography)

        # Compute new bounding box from transformed corners
        x_coords = transformed_corners[:, 0, 0]
        y_coords = transformed_corners[:, 0, 1]

        x_min, x_max = int(np.min(x_coords)), int(np.max(x_coords))
        y_min, y_max = int(np.min(y_coords)), int(np.max(y_coords))

        new_bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

        # Compute refined score based on inliers and reprojection error
        inlier_ratio = inliers / len(good_matches)
        refined_score = candidate.score * (1.0 + inlier_ratio * 0.5)  # Boost score

        # Create refined candidate
        refined = MatchCandidate(
            bbox_ref=new_bbox,
            score=refined_score,
            rotation_deg=candidate.rotation_deg,
            method="orb",
            inliers=inliers,
            debug={
                **candidate.debug,
                "homography": homography.tolist(),
                "inlier_ratio": inlier_ratio,
                "num_matches": len(good_matches)
            }
        )

        return refined

