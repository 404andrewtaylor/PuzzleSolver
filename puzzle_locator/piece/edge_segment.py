"""Edge detection and contour-based piece segmentation."""

import cv2
import numpy as np
from typing import Tuple, Optional

from .geometry import validate_mask_quality, get_bounding_box
from .segment import SegmentationError
from ..config import config


class EdgeBasedSegmenter:
    """Segments puzzle piece using edge detection and contour analysis."""

    def __init__(
        self,
        min_area_ratio: float = None,
        max_area_ratio: float = None
    ):
        """Initialize edge-based segmenter.

        Args:
            min_area_ratio: Minimum piece area as fraction of frame
            max_area_ratio: Maximum piece area as fraction of frame
        """
        from ..config import config
        self.min_area_ratio = min_area_ratio if min_area_ratio is not None else config.min_piece_area_ratio
        self.max_area_ratio = max_area_ratio if max_area_ratio is not None else config.max_piece_area_ratio

    def segment(self, frame: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Segment piece using edge detection.

        Args:
            frame: Input frame (BGR)

        Returns:
            Tuple of (mask, bbox) where:
            - mask: Binary mask (uint8, 0/255) with piece as foreground
            - bbox: (x, y, width, height) bounding box

        Raises:
            SegmentationError: If segmentation fails
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Canny edge detection
        edges = cv2.Canny(blurred, 50, 150)

        # Dilate edges to close gaps
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=2)

        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            raise SegmentationError("No edges detected - try better lighting or contrasting background")

        # Filter and score contours
        valid_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 100:  # Skip tiny noise
                continue

            # Calculate compactness (pieces are usually more compact than hands)
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                compactness = 4 * np.pi * area / (perimeter * perimeter)
                
                # Calculate bounding box aspect ratio
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = max(w, h) / max(min(w, h), 1)
                
                # Score: favor compact, reasonably sized, not too elongated
                score = compactness
                if 0.3 < aspect_ratio < 3.0:  # Not too elongated
                    score *= 1.2
                
                # Favor contours closer to center
                h_frame, w_frame = frame.shape[:2]
                cx = x + w / 2
                cy = y + h / 2
                center_dist = np.sqrt((cx - w_frame/2)**2 + (cy - h_frame/2)**2)
                center_score = 1.0 / (1.0 + center_dist / (w_frame/2))
                score *= (1.0 + center_score * 0.3)

                valid_contours.append((contour, score, area))

        if not valid_contours:
            raise SegmentationError("No valid piece contours found")

        # Sort by score and take best
        valid_contours.sort(key=lambda x: x[1], reverse=True)
        best_contour, _, _ = valid_contours[0]

        # Create mask from best contour
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [best_contour], -1, 255, -1)

        # Fill holes
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=3)

        # Validate mask quality
        is_valid, error_msg = validate_mask_quality(
            mask,
            self.min_area_ratio,
            self.max_area_ratio
        )
        if not is_valid:
            raise SegmentationError(f"Mask quality check failed: {error_msg}")

        # Get bounding box
        bbox = get_bounding_box(mask)
        if bbox is None:
            raise SegmentationError("Failed to compute bounding box")

        return mask, bbox


class GrabCutSegmenter:
    """Segments puzzle piece using GrabCut algorithm (interactive segmentation)."""

    def __init__(
        self,
        min_area_ratio: float = None,
        max_area_ratio: float = None
    ):
        """Initialize GrabCut segmenter.

        Args:
            min_area_ratio: Minimum piece area as fraction of frame
            max_area_ratio: Maximum piece area as fraction of frame
        """
        from ..config import config
        self.min_area_ratio = min_area_ratio if min_area_ratio is not None else config.min_piece_area_ratio
        self.max_area_ratio = max_area_ratio if max_area_ratio is not None else config.max_piece_area_ratio

    def segment(self, frame: np.ndarray, bbox_hint: Optional[Tuple[int, int, int, int]] = None) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Segment piece using GrabCut algorithm.

        Args:
            frame: Input frame (BGR)
            bbox_hint: Optional bounding box hint (x, y, w, h) for piece location

        Returns:
            Tuple of (mask, bbox) where:
            - mask: Binary mask (uint8, 0/255) with piece as foreground
            - bbox: (x, y, width, height) bounding box

        Raises:
            SegmentationError: If segmentation fails
        """
        h, w = frame.shape[:2]

        # Initialize mask
        mask = np.zeros((h, w), np.uint8)

        # Initialize background and foreground models
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        # If no bbox hint, use center region
        if bbox_hint is None:
            # Use center 40% of frame as initial foreground guess
            x = int(w * 0.3)
            y = int(h * 0.3)
            rect_w = int(w * 0.4)
            rect_h = int(h * 0.4)
            rect = (x, y, rect_w, rect_h)
        else:
            rect = bbox_hint

        # Run GrabCut
        cv2.grabCut(frame, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

        # Create binary mask (0 and 2 are background, 1 and 3 are foreground)
        mask2 = np.where((mask == 2) | (mask == 0), 0, 255).astype('uint8')

        # Refine with another iteration using the mask
        mask[mask2 == 255] = cv2.GC_FGD
        mask[mask2 == 0] = cv2.GC_BGD
        cv2.grabCut(frame, mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)

        # Final mask
        final_mask = np.where((mask == 2) | (mask == 0), 0, 255).astype('uint8')

        # Clean up mask
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

        # Validate mask quality
        is_valid, error_msg = validate_mask_quality(
            final_mask,
            self.min_area_ratio,
            self.max_area_ratio
        )
        if not is_valid:
            raise SegmentationError(f"Mask quality check failed: {error_msg}")

        # Get bounding box
        bbox = get_bounding_box(final_mask)
        if bbox is None:
            raise SegmentationError("Failed to compute bounding box")

        return final_mask, bbox

