"""Geometric utilities for piece processing."""

import cv2
import numpy as np
from typing import Tuple, Optional


def find_largest_contour(mask: np.ndarray) -> Optional[np.ndarray]:
    """Find the largest contour in a binary mask.

    Args:
        mask: Binary mask (uint8, 0/255)

    Returns:
        Largest contour or None if no contours found
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    return max(contours, key=cv2.contourArea)


def get_bounding_box(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Get bounding box of non-zero pixels in mask.

    Args:
        mask: Binary mask

    Returns:
        (x, y, width, height) or None if mask is empty
    """
    coords = np.column_stack(np.where(mask > 0))
    if len(coords) == 0:
        return None

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    return (x_min, y_min, x_max - x_min + 1, y_max - y_min + 1)


def validate_mask_quality(
    mask: np.ndarray,
    min_area_ratio: float = 0.01,
    max_area_ratio: float = 0.5
) -> Tuple[bool, str]:
    """Validate mask quality.

    Args:
        mask: Binary mask to validate
        min_area_ratio: Minimum area as fraction of frame
        max_area_ratio: Maximum area as fraction of frame

    Returns:
        Tuple of (is_valid, error_message)
    """
    h, w = mask.shape
    total_area = h * w
    mask_area = np.sum(mask > 0)

    area_ratio = mask_area / total_area

    # Check area bounds
    if area_ratio < min_area_ratio:
        return False, f"Mask too small ({area_ratio:.2%} of frame, minimum {min_area_ratio:.2%})"

    if area_ratio > max_area_ratio:
        return False, f"Mask too large ({area_ratio:.2%} of frame, maximum {max_area_ratio:.2%}). Try holding piece closer to camera or use a contrasting background."

    # Check for single main component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels < 2:
        return False, "No foreground components found"

    # Find largest component
    largest_component_idx = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
    largest_area = stats[largest_component_idx, cv2.CC_STAT_AREA]

    # Check that largest component is dominant (more lenient when holding piece)
    if largest_area < mask_area * 0.5:  # Reduced from 0.8 to allow hand+piece
        return False, "Multiple large components detected (try to isolate piece from hand)"

    return True, ""

