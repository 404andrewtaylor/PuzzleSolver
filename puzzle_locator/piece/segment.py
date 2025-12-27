"""Piece segmentation from background."""

import cv2
import numpy as np
from typing import Tuple, Optional, Literal

from .geometry import validate_mask_quality, get_bounding_box


class SegmentationError(Exception):
    """Exception raised when segmentation fails."""

    pass


class HSVBackgroundSegmenter:
    """Segments puzzle piece from solid-color background using HSV thresholding."""

    # HSV color ranges for common backgrounds
    BACKGROUND_RANGES = {
        "green": {
            "lower": np.array([40, 50, 50]),
            "upper": np.array([80, 255, 255])
        },
        "blue": {
            "lower": np.array([100, 50, 50]),
            "upper": np.array([130, 255, 255])
        },
        "black": {
            "lower": np.array([0, 0, 0]),
            "upper": np.array([180, 255, 50])  # Low value (brightness)
        }
    }

    def __init__(
        self,
        background_color: Literal["green", "blue", "black"] = "green",
        morph_kernel_size: int = 5,
        min_area_ratio: float = None,
        max_area_ratio: float = None
    ):
        """Initialize segmenter.

        Args:
            background_color: Expected background color
            morph_kernel_size: Size of morphological operation kernel
            min_area_ratio: Minimum piece area as fraction of frame
            max_area_ratio: Maximum piece area as fraction of frame
        """
        if background_color not in self.BACKGROUND_RANGES:
            raise ValueError(f"Unknown background color: {background_color}")

        # Use config defaults if not specified
        from ..config import config
        self.background_color = background_color
        self.morph_kernel = np.ones((morph_kernel_size, morph_kernel_size), np.uint8)
        self.min_area_ratio = min_area_ratio if min_area_ratio is not None else config.min_piece_area_ratio
        self.max_area_ratio = max_area_ratio if max_area_ratio is not None else config.max_piece_area_ratio

    def segment(self, frame: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Segment piece from background.

        Args:
            frame: Input frame (BGR)

        Returns:
            Tuple of (mask, bbox) where:
            - mask: Binary mask (uint8, 0/255) with piece as foreground
            - bbox: (x, y, width, height) bounding box

        Raises:
            SegmentationError: If segmentation fails
        """
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Get background color range
        color_range = self.BACKGROUND_RANGES[self.background_color]
        lower = color_range["lower"]
        upper = color_range["upper"]

        # Threshold background
        background_mask = cv2.inRange(hsv, lower, upper)

        # Invert to get foreground (piece)
        piece_mask = cv2.bitwise_not(background_mask)

        # Morphological operations to clean mask
        # Close: fill small holes
        piece_mask = cv2.morphologyEx(piece_mask, cv2.MORPH_CLOSE, self.morph_kernel, iterations=2)
        # Open: remove small noise
        piece_mask = cv2.morphologyEx(piece_mask, cv2.MORPH_OPEN, self.morph_kernel, iterations=1)

        # Find all contours
        contours, _ = cv2.findContours(piece_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise SegmentationError("No piece detected - ensure piece is on contrasting background")

        # If multiple contours, try to find the most "piece-like" one
        # Pieces are usually more compact/rectangular than hands
        if len(contours) > 1:
            # Score each contour by compactness (area / perimeter^2)
            # More compact = more likely to be a piece
            best_contour = None
            best_score = 0
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 100:  # Skip tiny noise
                    continue
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    compactness = 4 * np.pi * area / (perimeter * perimeter)
                    # Also favor contours closer to center (pieces are usually centered)
                    M = cv2.moments(contour)
                    if M["m00"] > 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        h, w = frame.shape[:2]
                        center_dist = np.sqrt((cx - w/2)**2 + (cy - h/2)**2)
                        center_score = 1.0 / (1.0 + center_dist / (w/2))  # Closer to center = higher score
                        score = compactness * 0.7 + center_score * 0.3
                        
                        if score > best_score:
                            best_score = score
                            best_contour = contour
            
            if best_contour is not None:
                largest_contour = best_contour
            else:
                # Fall back to largest
                largest_contour = max(contours, key=cv2.contourArea)
        else:
            largest_contour = contours[0]

        # Create clean mask from selected contour
        clean_mask = np.zeros_like(piece_mask)
        cv2.drawContours(clean_mask, [largest_contour], -1, 255, -1)

        # Fill holes
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, self.morph_kernel, iterations=3)

        # Validate mask quality
        is_valid, error_msg = validate_mask_quality(
            clean_mask,
            self.min_area_ratio,
            self.max_area_ratio
        )
        if not is_valid:
            raise SegmentationError(f"Mask quality check failed: {error_msg}")

        # Get bounding box
        bbox = get_bounding_box(clean_mask)
        if bbox is None:
            raise SegmentationError("Failed to compute bounding box")

        return clean_mask, bbox

