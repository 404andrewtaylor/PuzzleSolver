"""Pytest configuration and fixtures."""

import pytest
import numpy as np
import cv2
from pathlib import Path


@pytest.fixture
def sample_image():
    """Generate a sample test image."""
    # Create a colorful test image
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (200, 200), (255, 0, 0), -1)  # Blue
    cv2.rectangle(img, (200, 0), (400, 200), (0, 255, 0), -1)  # Green
    cv2.rectangle(img, (400, 0), (600, 200), (0, 0, 255), -1)  # Red
    cv2.rectangle(img, (0, 200), (200, 400), (255, 255, 0), -1)  # Cyan
    cv2.rectangle(img, (200, 200), (400, 400), (255, 0, 255), -1)  # Magenta
    cv2.rectangle(img, (400, 200), (600, 400), (0, 255, 255), -1)  # Yellow
    return img


@pytest.fixture
def sample_mask():
    """Generate a sample binary mask."""
    mask = np.zeros((400, 600), dtype=np.uint8)
    cv2.ellipse(mask, (300, 200), (150, 100), 0, 0, 360, 255, -1)
    return mask


@pytest.fixture
def mock_camera_frame():
    """Generate a mock camera frame with piece on background."""
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Green background
    frame[:, :] = [0, 128, 0]

    # Add a "piece" (colored rectangle)
    cv2.rectangle(frame, (500, 300), (700, 500), (255, 255, 255), -1)
    cv2.rectangle(frame, (520, 320), (680, 480), (100, 150, 200), -1)

    return frame

