"""Grid-based patch extraction for reference image."""

import numpy as np
from typing import Tuple, Optional


def factorize_piece_count(piece_count: int, aspect_ratio: float) -> Tuple[int, int]:
    """Find optimal grid dimensions (rows, cols) for given piece count.

    Args:
        piece_count: Total number of puzzle pieces
        aspect_ratio: Reference image aspect ratio (width/height)

    Returns:
        Tuple of (rows, cols) that minimizes aspect mismatch
    """
    if piece_count <= 0:
        raise ValueError("Piece count must be positive")

    best_rows, best_cols = 1, piece_count
    best_score = float('inf')

    # Find all divisor pairs
    for r in range(1, int(piece_count ** 0.5) + 1):
        if piece_count % r == 0:
            c = piece_count // r
            grid_aspect = c / r
            # Score: difference from target aspect ratio, penalize extreme ratios
            score = abs(grid_aspect - aspect_ratio)
            # Penalize extreme aspect mismatches
            if grid_aspect > 3.0 or grid_aspect < 0.33:
                score *= 2.0

            if score < best_score:
                best_score = score
                best_rows, best_cols = r, c

    return best_rows, best_cols


def extract_patches(
    image: np.ndarray,
    rows: int,
    cols: int,
    overlap_margin: float = 0.1
) -> list[Tuple[int, int, int, int]]:
    """Extract grid-based patches from reference image.

    Args:
        image: Reference image
        rows: Number of rows in grid
        cols: Number of columns in grid
        overlap_margin: Overlap margin as fraction of cell size (default: 0.1 = 10%)

    Returns:
        List of patch bounding boxes (x, y, w, h) in reference coordinates
    """
    h, w = image.shape[:2]

    cell_w = w / cols
    cell_h = h / rows

    margin_w = int(cell_w * overlap_margin)
    margin_h = int(cell_h * overlap_margin)

    patches = []

    for r in range(rows):
        for c in range(cols):
            # Calculate patch bounds with overlap
            x = max(0, int(c * cell_w - margin_w))
            y = max(0, int(r * cell_h - margin_h))
            x2 = min(w, int((c + 1) * cell_w + margin_w))
            y2 = min(h, int((r + 1) * cell_h + margin_h))

            patch_w = x2 - x
            patch_h = y2 - y

            patches.append((x, y, patch_w, patch_h))

    return patches

