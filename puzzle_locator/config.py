"""Configuration management for puzzle locator."""

from dataclasses import dataclass
from typing import Literal


@dataclass
class Config:
    """Application configuration with defaults."""

    # Camera settings
    camera_backend: str = "opencv"
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720

    # Segmentation settings
    background_color: Literal["green", "blue", "black"] = "green"
    min_piece_area_ratio: float = 0.01  # Minimum piece area as fraction of frame
    max_piece_area_ratio: float = 0.8  # Maximum piece area as fraction of frame (increased to allow hand+piece)

    # Piece normalization
    border_erosion_ratio: float = 0.05  # Erode mask by 5% of min dimension
    rotation_variants: list[int] = None  # Will default to [0, 90, 180, 270]

    # Reference processing
    pyramid_scales: list[float] = None  # Will default to [1.0, 0.5, 0.25]
    template_match_method: int = None  # Will default to cv2.TM_CCOEFF_NORMED

    # Matching settings
    coarse_top_k: int = 30  # Number of candidates from template matching
    refine_top_k: int = 10  # Number of candidates to refine with ORB
    final_top_k: int = 5  # Final number of results to return

    # ORB settings
    orb_max_features: int = 500
    orb_scale_factor: float = 1.2
    orb_n_levels: int = 8

    # Homography settings
    ransac_threshold: float = 3.0
    min_inliers: int = 10
    lowe_ratio_threshold: float = 0.75

    # Confidence scoring
    confidence_threshold: float = 0.1  # Below this, mark as ambiguous

    # UI settings
    display_scale: float = 0.5  # Scale factor for displaying images
    auto_capture_stability_ms: int = 500  # Milliseconds of stability for auto-capture
    auto_capture_threshold: float = 0.01  # Frame difference threshold

    def __post_init__(self):
        """Set default values for mutable fields."""
        if self.rotation_variants is None:
            self.rotation_variants = [0, 90, 180, 270]
        if self.pyramid_scales is None:
            self.pyramid_scales = [1.0, 0.5, 0.25]
        if self.template_match_method is None:
            import cv2
            self.template_match_method = cv2.TM_CCOEFF_NORMED


# Global configuration instance
config = Config()

