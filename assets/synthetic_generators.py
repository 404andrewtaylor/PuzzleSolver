"""Synthetic test data generators."""

import numpy as np
import cv2
from typing import Tuple


def generate_test_puzzle_image(width: int = 2000, height: int = 1500, rows: int = 20, cols: int = 15) -> np.ndarray:
    """Generate a synthetic puzzle image by dividing into grid.

    Args:
        width: Image width
        height: Image height
        rows: Number of rows in grid
        cols: Number of columns in grid

    Returns:
        Generated puzzle image (BGR)
    """
    image = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)

    # Add some structure with colored regions
    cell_w = width // cols
    cell_h = height // rows

    for r in range(rows):
        for c in range(cols):
            x = c * cell_w
            y = r * cell_h

            # Add some color variation
            color = np.random.randint(50, 255, 3)
            cv2.rectangle(image, (x, y), (x + cell_w, y + cell_h), color.tolist(), -1)

            # Add some texture
            noise = np.random.randint(-30, 30, (cell_h, cell_w, 3))
            image[y:y+cell_h, x:x+cell_w] = np.clip(
                image[y:y+cell_h, x:x+cell_w].astype(np.int16) + noise,
                0, 255
            ).astype(np.uint8)

    return image


def extract_piece_from_grid(
    image: np.ndarray,
    rows: int,
    cols: int,
    piece_row: int,
    piece_col: int,
    rotation_deg: int = 0
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Extract a piece from grid-based puzzle image.

    Args:
        image: Puzzle image
        rows: Number of rows in grid
        cols: Number of columns in grid
        piece_row: Row index of piece (0-indexed)
        piece_col: Column index of piece (0-indexed)
        rotation_deg: Rotation to apply (0, 90, 180, 270)

    Returns:
        Tuple of (piece_image, bbox_in_reference) where bbox is (x, y, w, h)
    """
    h, w = image.shape[:2]
    cell_w = w // cols
    cell_h = h // rows

    x = piece_col * cell_w
    y = piece_row * cell_h

    # Extract with small margin
    margin = 5
    piece = image[
        max(0, y - margin):min(h, y + cell_h + margin),
        max(0, x - margin):min(w, x + cell_w + margin)
    ]

    # Apply rotation
    if rotation_deg != 0:
        from puzzle_locator.util.image import rotate_image
        piece = rotate_image(piece, rotation_deg)

    bbox = (x, y, cell_w, cell_h)

    return piece, bbox


def create_piece_on_background(
    piece_image: np.ndarray,
    background_color: str = "green",
    frame_size: Tuple[int, int] = (1280, 720)
) -> np.ndarray:
    """Place piece on colored background for testing.

    Args:
        piece_image: Piece image to place
        background_color: Background color ("green", "blue", "black")
        frame_size: Frame size (width, height)

    Returns:
        Frame with piece on background
    """
    frame = np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)

    # Set background color
    color_map = {
        "green": [0, 128, 0],
        "blue": [128, 0, 0],
        "black": [0, 0, 0]
    }
    frame[:, :] = color_map.get(background_color, [0, 128, 0])

    # Center piece in frame
    ph, pw = piece_image.shape[:2]
    fh, fw = frame.shape[:2]

    x = (fw - pw) // 2
    y = (fh - ph) // 2

    # Place piece
    frame[y:y+ph, x:x+pw] = piece_image

    return frame

