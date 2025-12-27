"""Image processing utilities."""

import cv2
import numpy as np
from typing import Tuple, Optional


def compute_gradient_magnitude(image: np.ndarray) -> np.ndarray:
    """Compute gradient magnitude image using Sobel operators.

    Args:
        image: Input image (BGR or grayscale)

    Returns:
        Gradient magnitude image (uint8)
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Compute gradients
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

    # Compute magnitude
    magnitude = np.sqrt(grad_x**2 + grad_y**2)

    # Normalize to 0-255
    magnitude = np.clip(magnitude, 0, 255).astype(np.uint8)

    return magnitude


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to luminance.

    Args:
        image: Input BGR image
        clip_limit: CLAHE clip limit
        tile_grid_size: Grid size for CLAHE

    Returns:
        Enhanced BGR image
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def resize_with_aspect_ratio(image: np.ndarray, max_dim: int) -> np.ndarray:
    """Resize image maintaining aspect ratio.

    Args:
        image: Input image
        max_dim: Maximum dimension (width or height)

    Returns:
        Resized image
    """
    h, w = image.shape[:2]
    if h > w:
        new_h = max_dim
        new_w = int(w * (max_dim / h))
    else:
        new_w = max_dim
        new_h = int(h * (max_dim / w))

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def erode_mask(mask: np.ndarray, erosion_pixels: int) -> np.ndarray:
    """Erode binary mask by specified number of pixels.

    Args:
        mask: Binary mask (uint8, 0/255)
        erosion_pixels: Number of pixels to erode

    Returns:
        Eroded mask
    """
    if erosion_pixels <= 0:
        return mask

    kernel = np.ones((erosion_pixels * 2 + 1, erosion_pixels * 2 + 1), np.uint8)
    return cv2.erode(mask, kernel, iterations=1)


def rotate_image(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image by specified angle.

    Args:
        image: Input image
        angle_deg: Rotation angle in degrees (positive = counterclockwise)

    Returns:
        Rotated image
    """
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    # Calculate new dimensions
    cos = np.abs(matrix[0, 0])
    sin = np.abs(matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    # Adjust rotation matrix for new dimensions
    matrix[0, 2] += (new_w / 2) - center[0]
    matrix[1, 2] += (new_h / 2) - center[1]

    return cv2.warpAffine(image, matrix, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def build_pyramid(image: np.ndarray, scales: list[float]) -> list[np.ndarray]:
    """Build multi-resolution image pyramid.

    Args:
        image: Input image
        scales: List of scale factors (1.0 = original size)

    Returns:
        List of scaled images
    """
    pyramid = []
    for scale in scales:
        if scale == 1.0:
            pyramid.append(image.copy())
        else:
            h, w = image.shape[:2]
            new_w = int(w * scale)
            new_h = int(h * scale)
            scaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            pyramid.append(scaled)
    return pyramid

