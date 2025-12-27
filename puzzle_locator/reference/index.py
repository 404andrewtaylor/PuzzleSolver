"""Reference index builder for template matching."""

import numpy as np
from typing import Optional

from .normalize import ReferenceModel
from .patching import factorize_piece_count, extract_patches
from .storage import ReferenceIndex


class ReferenceIndexer:
    """Builds and manages reference image indices for matching."""

    def build(
        self,
        reference_model: ReferenceModel,
        piece_count: Optional[int] = None,
        rows: Optional[int] = None,
        cols: Optional[int] = None
    ) -> ReferenceIndex:
        """Build reference index from normalized reference.

        Args:
            reference_model: Normalized reference model
            piece_count: Total number of puzzle pieces (used to infer grid)
            rows: Explicit number of rows (overrides piece_count inference)
            cols: Explicit number of columns (overrides piece_count inference)

        Returns:
            ReferenceIndex with patch information
        """
        h, w = reference_model.ref_image.shape[:2]
        aspect_ratio = w / h

        # Determine grid dimensions
        if rows is not None and cols is not None:
            # Explicit grid provided
            pass
        elif piece_count is not None:
            # Infer from piece count
            rows, cols = factorize_piece_count(piece_count, aspect_ratio)
        else:
            # Default: use a reasonable grid based on image size
            # Estimate ~1000 pieces for typical puzzle
            rows, cols = factorize_piece_count(1000, aspect_ratio)

        # Extract patch bounding boxes
        patches = extract_patches(reference_model.ref_image, rows, cols)
        patch_bboxes = np.array(patches, dtype=np.int32)

        # Get pyramid scales from reference model
        pyramid_scales = reference_model.metadata.get('pyramid_scales', [1.0, 0.5, 0.25])

        return ReferenceIndex(
            rows=rows,
            cols=cols,
            piece_count=rows * cols,
            patch_bboxes=patch_bboxes,
            ref_shape=(h, w),
            pyramid_scales=pyramid_scales,
        )

