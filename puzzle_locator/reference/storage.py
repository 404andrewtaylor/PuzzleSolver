"""Reference index storage and persistence."""

import numpy as np
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, asdict
import json


@dataclass
class ReferenceIndex:
    """Stores precomputed reference data for matching."""

    # Grid information
    rows: int
    cols: int
    piece_count: int

    # Patch bounding boxes (N x 4: x, y, w, h)
    patch_bboxes: np.ndarray

    # Reference image metadata
    ref_shape: tuple  # (height, width)
    pyramid_scales: list[float]

    # Optional: precomputed features per patch (for future use)
    # For now, we'll compute gradients on-the-fly during matching

    def __post_init__(self):
        """Validate index data."""
        if len(self.patch_bboxes.shape) != 2 or self.patch_bboxes.shape[1] != 4:
            raise ValueError("patch_bboxes must be N x 4 array")
        if self.rows * self.cols != len(self.patch_bboxes):
            raise ValueError("rows * cols must equal number of patches")


def save_index(index: ReferenceIndex, filepath: str) -> None:
    """Save reference index to disk.

    Args:
        index: ReferenceIndex to save
        filepath: Path to save index file (.npz format)
    """
    filepath = Path(filepath)
    if filepath.suffix != '.npz':
        filepath = filepath.with_suffix('.npz')

    # Save numpy arrays
    np.savez(
        str(filepath),
        patch_bboxes=index.patch_bboxes,
        rows=index.rows,
        cols=index.cols,
        piece_count=index.piece_count,
        ref_shape=index.ref_shape,
        pyramid_scales=np.array(index.pyramid_scales),
    )


def load_index(filepath: str) -> ReferenceIndex:
    """Load reference index from disk.

    Args:
        filepath: Path to index file

    Returns:
        Loaded ReferenceIndex
    """
    data = np.load(filepath, allow_pickle=True)

    return ReferenceIndex(
        rows=int(data['rows']),
        cols=int(data['cols']),
        piece_count=int(data['piece_count']),
        patch_bboxes=data['patch_bboxes'],
        ref_shape=tuple(data['ref_shape']),
        pyramid_scales=list(data['pyramid_scales']),
    )

