"""Reference image normalization and preprocessing."""

import cv2
import numpy as np
from PIL import Image as PILImage
from typing import Optional, Tuple
from dataclasses import dataclass

# Register HEIF/HEIC support if available
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass  # HEIF support not available, will fail gracefully

from ..util.image import build_pyramid, compute_gradient_magnitude


@dataclass
class ReferenceModel:
    """Represents a processed reference image."""

    ref_image: np.ndarray  # Original normalized reference (BGR)
    ref_gray: np.ndarray  # Grayscale version
    ref_gradient: np.ndarray  # Gradient magnitude image
    pyramid: list[np.ndarray]  # Multi-scale pyramid (BGR)
    pyramid_gray: list[np.ndarray]  # Multi-scale pyramid (grayscale)
    pyramid_gradient: list[np.ndarray]  # Multi-scale pyramid (gradient)
    crop_box: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h) if cropped
    rectification_transform: Optional[np.ndarray] = None  # Homography matrix if rectified
    metadata: dict = None  # Additional metadata

    def __post_init__(self):
        """Initialize metadata if None."""
        if self.metadata is None:
            self.metadata = {}


class ReferenceNormalizer:
    """Handles reference image loading, normalization, and pyramid building."""

    def __init__(self, pyramid_scales: list[float] = None):
        """Initialize normalizer.

        Args:
            pyramid_scales: List of scale factors for pyramid (default: [1.0, 0.5, 0.25])
        """
        if pyramid_scales is None:
            pyramid_scales = [1.0, 0.5, 0.25]
        self.pyramid_scales = pyramid_scales

    def load_from_file(self, filepath: str) -> np.ndarray:
        """Load reference image from file.

        Args:
            filepath: Path to image file

        Returns:
            Loaded image (BGR)
        """
        # Try OpenCV first
        image = cv2.imread(filepath)
        
        # If OpenCV fails, try PIL/Pillow as fallback (more robust)
        if image is None:
            try:
                pil_image = PILImage.open(filepath)
                # Convert PIL image to numpy array (RGB)
                image_rgb = np.array(pil_image)
                # Convert RGB to BGR for OpenCV compatibility
                if len(image_rgb.shape) == 3:
                    image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
                else:
                    # Grayscale image
                    image = image_rgb
            except Exception as e:
                raise ValueError(f"Failed to load image from {filepath}: {e}")
        
        if image is None or image.size == 0:
            raise ValueError(f"Failed to load image from {filepath} - file may be corrupted or unsupported format")
        
        return image

    def crop(self, image: np.ndarray, crop_box: Tuple[int, int, int, int]) -> np.ndarray:
        """Crop image to specified region.

        Args:
            image: Input image
            crop_box: (x, y, width, height) crop region

        Returns:
            Cropped image
        """
        x, y, w, h = crop_box
        return image[y:y+h, x:x+w]

    def rectify_perspective(
        self,
        image: np.ndarray,
        corners: list[Tuple[int, int]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Rectify perspective using 4 corner points.

        Args:
            image: Input image
            corners: List of 4 corner points [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]

        Returns:
            Tuple of (rectified_image, homography_matrix)
        """
        if len(corners) != 4:
            raise ValueError("Must provide exactly 4 corner points")

        # Source points (corners in image)
        src_pts = np.array(corners, dtype=np.float32)

        # Destination points (rectangle)
        # Calculate dimensions
        width = max(
            np.linalg.norm(corners[0] - corners[1]),
            np.linalg.norm(corners[2] - corners[3])
        )
        height = max(
            np.linalg.norm(corners[1] - corners[2]),
            np.linalg.norm(corners[3] - corners[0])
        )

        dst_pts = np.array([
            [0, 0],
            [width, 0],
            [width, height],
            [0, height]
        ], dtype=np.float32)

        # Compute homography
        homography, _ = cv2.findHomography(src_pts, dst_pts)

        # Warp image
        rectified = cv2.warpPerspective(
            image,
            homography,
            (int(width), int(height)),
            flags=cv2.INTER_LINEAR
        )

        return rectified, homography

    def normalize(
        self,
        image: np.ndarray,
        crop_box: Optional[Tuple[int, int, int, int]] = None,
        rectification_corners: Optional[list[Tuple[int, int]]] = None
    ) -> ReferenceModel:
        """Normalize reference image and build processing structures.

        Args:
            image: Input reference image (BGR)
            crop_box: Optional crop region (x, y, w, h)
            rectification_corners: Optional 4 corner points for perspective rectification

        Returns:
            ReferenceModel with processed images
        """
        # Apply crop if specified
        if crop_box is not None:
            image = self.crop(image, crop_box)
        else:
            crop_box = None

        # Apply perspective rectification if specified
        rectification_transform = None
        if rectification_corners is not None:
            image, rectification_transform = self.rectify_perspective(image, rectification_corners)

        # Convert to grayscale
        ref_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Compute gradient magnitude
        ref_gradient = compute_gradient_magnitude(image)

        # Build multi-scale pyramid
        pyramid = build_pyramid(image, self.pyramid_scales)
        pyramid_gray = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img for img in pyramid]
        pyramid_gradient = [compute_gradient_magnitude(img) for img in pyramid]

        return ReferenceModel(
            ref_image=image,
            ref_gray=ref_gray,
            ref_gradient=ref_gradient,
            pyramid=pyramid,
            pyramid_gray=pyramid_gray,
            pyramid_gradient=pyramid_gradient,
            crop_box=crop_box,
            rectification_transform=rectification_transform,
            metadata={"original_shape": image.shape, "pyramid_scales": self.pyramid_scales}
        )

