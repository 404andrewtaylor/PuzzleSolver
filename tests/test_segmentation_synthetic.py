"""Tests for piece segmentation on synthetic data."""

import pytest
import numpy as np
import cv2
from puzzle_locator.piece.segment import HSVBackgroundSegmenter, SegmentationError


def test_green_background_segmentation(mock_camera_frame):
    """Test segmentation on green background."""
    segmenter = HSVBackgroundSegmenter(background_color="green")
    mask, bbox = segmenter.segment(mock_camera_frame)

    assert mask is not None
    assert mask.shape == mock_camera_frame.shape[:2]
    assert bbox is not None
    assert len(bbox) == 4

    # Check that mask has foreground pixels
    assert np.sum(mask > 0) > 0


def test_segmentation_fails_no_piece():
    """Test that segmentation fails when no piece is present."""
    # Pure green background
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :] = [0, 128, 0]  # Green

    segmenter = HSVBackgroundSegmenter(background_color="green")

    with pytest.raises(SegmentationError):
        segmenter.segment(frame)

