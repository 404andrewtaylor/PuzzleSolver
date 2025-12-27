"""Piece normalization and rotation variant generation."""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional

from ..util.image import erode_mask, rotate_image
from ..config import config


@dataclass
class PieceVariant:
    """Represents a rotated/normalized piece variant."""

    img: np.ndarray  # Normalized piece image (BGR or grayscale)
    gradient: np.ndarray  # Gradient magnitude image
    rotation_deg: float  # Rotation angle in degrees
    mask: Optional[np.ndarray] = None  # Optional mask for this variant


@dataclass
class PieceObservation:
    """Represents an observed puzzle piece."""

    frame: np.ndarray  # Original frame
    mask: np.ndarray  # Binary mask (uint8, 0/255)
    piece_rgba: np.ndarray  # Cropped piece with alpha channel
    bbox: tuple  # (x, y, w, h) bounding box
    variants: list[PieceVariant]  # Rotation variants


class PieceNormalizer:
    """Normalizes puzzle pieces for matching."""

    def __init__(
        self,
        border_erosion_ratio: float = None,
        rotation_variants: list[int] = None
    ):
        """Initialize normalizer.

        Args:
            border_erosion_ratio: Ratio of min dimension to erode from border
            rotation_variants: List of rotation angles in degrees
        """
        self.border_erosion_ratio = border_erosion_ratio or config.border_erosion_ratio
        self.rotation_variants = rotation_variants or config.rotation_variants

    def normalize(
        self,
        frame: np.ndarray,
        mask: np.ndarray,
        bbox: tuple
    ) -> PieceObservation:
        """Normalize piece from frame.

        Args:
            frame: Original frame (BGR)
            mask: Binary mask (uint8, 0/255)
            bbox: Bounding box (x, y, w, h)

        Returns:
            PieceObservation with normalized piece and variants
        """
        x, y, w, h = bbox

        # Crop frame and mask to bounding box
        piece_bgr = frame[y:y+h, x:x+w].copy()
        piece_mask = mask[y:y+h, x:x+w].copy()

        # Create RGBA image with alpha channel
        piece_rgba = cv2.cvtColor(piece_bgr, cv2.COLOR_BGR2BGRA)
        piece_rgba[:, :, 3] = piece_mask

        # Erode mask to suppress border
        min_dim = min(w, h)
        erosion_pixels = int(min_dim * self.border_erosion_ratio)
        if erosion_pixels > 0:
            eroded_mask = erode_mask(piece_mask, erosion_pixels)
        else:
            eroded_mask = piece_mask.copy()

        # Ensure eroded mask is not empty
        if np.sum(eroded_mask > 0) < 100:  # Minimum 100 pixels
            eroded_mask = piece_mask.copy()  # Fall back to original

        # Generate rotation variants
        variants = []
        for angle in self.rotation_variants:
            # Rotate piece
            rotated_bgr = rotate_image(piece_bgr, angle)
            rotated_mask = rotate_image(piece_mask, angle)

            # Apply eroded mask to rotated piece
            # For rotation, we need to erode the rotated mask
            min_dim_rotated = min(rotated_bgr.shape[:2])
            erosion_rotated = int(min_dim_rotated * self.border_erosion_ratio)
            if erosion_rotated > 0:
                rotated_eroded_mask = erode_mask(rotated_mask, erosion_rotated)
            else:
                rotated_eroded_mask = rotated_mask.copy()

            # Apply mask to piece (set background to black)
            masked_piece = rotated_bgr.copy()
            masked_piece[rotated_eroded_mask == 0] = 0

            # Compute gradient magnitude
            from ..util.image import compute_gradient_magnitude
            gradient = compute_gradient_magnitude(masked_piece)

            variant = PieceVariant(
                img=masked_piece,
                gradient=gradient,
                rotation_deg=angle,
                mask=rotated_eroded_mask
            )
            variants.append(variant)

        return PieceObservation(
            frame=frame,
            mask=mask,
            piece_rgba=piece_rgba,
            bbox=bbox,
            variants=variants
        )

