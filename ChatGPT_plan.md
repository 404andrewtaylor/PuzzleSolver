## Assumptions and constraints (explicit)

1. **Reference image**: You have (or can capture) a single “target” image that represents the final solved puzzle (box art / poster / a high-quality photo of the completed puzzle).
2. **Query image**: You can present a **single puzzle piece** to the iPhone camera, ideally on a **high-contrast, matte background** (e.g., black/green felt) under stable lighting.
3. **Output**: The system returns **(a)** a highlighted region in the reference image and **(b)** an estimated piece rotation (0/90/180/270 or continuous angle) and **(c)** a confidence score + top‑K alternatives for ambiguous pieces.

Key practical limitation: some pieces (e.g., large uniform sky/sea gradients) are intrinsically low-information; any system will sometimes be ambiguous and should return **top‑K** candidates rather than a single answer.

---

## 1) First-principles approach and task decomposition

At core, this is a **localization / retrieval** problem:

* A piece’s printed texture is (approximately) a **sub-image** of the final puzzle image, transformed by:

  * rotation (often arbitrary),
  * scale differences (camera distance),
  * perspective (if held at angle),
  * lighting/color shifts,
  * occlusion from fingers or background,
  * missing pixels around irregular borders.

A workable system needs these conceptual stages:

### A. Capture & device integration

**Goal:** Get frames from the iPhone camera into a macOS process.

Tasks:

1. Enumerate camera devices on macOS; select the iPhone (Continuity Camera) when available.
2. Provide a “capture still” function (manual shutter + optional auto-capture when the frame is stable).
3. Handle camera permission + failure modes.

Notes:

* Apple’s Continuity Camera allows using an iPhone as a Mac camera, wired or wireless, assuming same Apple Account and proximity requirements. ([Apple Support][1])
* OpenCV-based capture has known macOS issues with Continuity Camera requiring Info.plist keys and/or AVFoundation backend selection. ([GitHub][2])

### B. Reference image ingestion and normalization

**Goal:** Create a canonical “reference puzzle image” that everything matches against.

Tasks:

1. Load reference image from file (and optionally capture it from camera).
2. Crop to the puzzle artwork region (remove borders/text).
3. Optionally perform perspective rectification (user clicks 4 corners or automatic document detection).
4. Downsample into a multi-resolution pyramid for faster coarse-to-fine matching.

### C. Piece segmentation (extract piece pixels from background)

**Goal:** Produce a clean binary mask isolating the piece.

Tasks:

1. Detect piece region in the frame:

   * Classical CV (recommended MVP): background color thresholding in HSV/Lab + contour selection.
   * ML fallback: promptable segmentation (e.g., Segment Anything) when background isn’t controlled. ([GitHub][3])
2. Clean mask (morphological open/close, hole filling).
3. Validate mask quality (area thresholds, contour sanity checks).

If you can enforce a **solid-color background** (e.g., green), this becomes dramatically easier and more reliable; open-source pipelines explicitly assume this (HSV thresholding + contours). ([GitHub][4])

### D. Piece normalization (make matching easier)

**Goal:** Convert a segmented piece into a stable representation.

Tasks:

1. Crop tight bounding box around mask.
2. Remove background by alpha-masking.
3. Reduce border influence:

   * erode mask inward by N pixels to focus on interior artwork (less cardboard edge).
4. Normalize photometrics:

   * simple white-balance / gray-world,
   * CLAHE on luminance (optional).
5. Generate rotated variants (0/90/180/270) and optionally a continuous angle estimate.

### E. Matching: “where does this piece go?”

You need a matcher that’s robust to real-world noise and still fast.

Two complementary strategies are common:

#### Strategy E1: Feature matching + homography (classical, precise when it works)

* Extract local keypoints/descriptors from the piece and from the reference (SIFT/ORB).
* Match descriptors (e.g., FLANN), filter with ratio test, then compute a homography with RANSAC.
* The homography maps piece pixels into reference coordinates → gives location and rotation.

This is a known, tested approach in multiple puzzle solver repos (SIFT + FLANN + filtering). ([GitHub][5])

Failure mode: low-texture pieces produce too few keypoints.

#### Strategy E2: Image-embedding retrieval (robust to low keypoint density)

* Compute a learned embedding (e.g., CLIP image encoder) for:

  * the piece interior,
  * candidate patches of the reference.
* Do nearest-neighbor search to find the most similar patch → yields approximate location.
  Open-source projects exist that use CLIP for puzzle piece placement. ([GitHub][6])

This is usually less “pixel-accurate” than homography but more stable on low-texture regions.

#### Recommended: Hybrid E2 → E1 refinement

1. Use embeddings to produce top‑K candidate regions quickly.
2. Run SIFT/homography only on those top candidates for precise localization/orientation.
3. If refinement fails, fall back to the embedding-based result.

### F. UX: show the answer in a way that helps assembly

Tasks:

1. Display reference image with an overlay rectangle/polygon + rotation indicator.
2. Display top‑K candidates as clickable alternatives when confidence is low.
3. Provide “confidence” telemetry and debugging views (mask preview, keypoints, matches).

### G. Persistence / project state

Tasks:

1. Save reference image + rectification transform + precomputed index to disk.
2. Cache embeddings/features so matching is instantaneous after setup.

### H. Testing & verification

Tasks:

1. Synthetic dataset generator (critical): take any image, cut into a grid to simulate pieces, apply rotations/backgrounds, and verify the predicted location.
2. Real-world validation: record short capture sessions and evaluate hit rate, top‑K hit rate, median error.

---

## 2) Existing open-source building blocks (GitHub) and “known solutions”

Below are **directly reusable** patterns (not necessarily drop-in libraries):

### A. “Find this piece inside a big puzzle image” projects

These are very close to your goal.

* **jasperslits/puzzlepiecefinder**: explicitly “Find a puzzle piece in a big puzzle”; pipeline includes a camera device (ESP32-cam), a Python server, and a websocket UI; it describes taking a high-quality photo of the completed puzzle and then matching a piece photo against it. ([GitHub][7])
  Reuse value: end-to-end architecture pattern + server/result display concept.

* **tiagompita/puzzle-piece-finder**: “recognition and localization system” with multi-scale template matching, GPU acceleration, and a GUI; code is organized into acquisition/features/matching/gui modules. ([GitHub][8])
  Reuse value: multi-scale matching utilities, GUI patterns, module decomposition.

### B. Classical CV puzzle solvers (segmentation + feature matching)

* **davidlavy88/jigsawpuzzlesolver**: documents a classical pipeline: threshold → contours → extract pieces → SIFT → FLANN matching. ([GitHub][5])
  Reuse value: SIFT/FLANN matching scaffolding.

* **kangzou-s/OpenCV-Jigsaw**: segmentation and orientation on colored background using HSV thresholding + contour extraction + convex hull/convexity + rotation/cropping. ([GitHub][4])
  Reuse value: reliable “piece extraction on controlled background” approach.

* **Alya0/Jigsaw-Puzzle-Solver**: hybrid approach; uses edge piece strategy and mentions SIFT similarity vs hint image + geometric edge typing and color correlation. ([GitHub][9])
  Reuse value: combining geometry + appearance, and corner/edge-first heuristics.

### C. Learned segmentation / robust masking

* **facebookresearch/segment-anything (SAM)**: promptable segmentation, open-source, includes Python API and model checkpoints; useful as a “when classical segmentation fails” fallback. ([GitHub][3])
  Reuse value: robust masking in unconstrained backgrounds.

### D. Mac + iPhone camera integration references

* Apple Support documentation confirms Continuity Camera usage patterns and prerequisites (same Apple Account, proximity, wireless or USB). ([Apple Support][1])
* OpenCV issue threads document required Info.plist keys like `NSCameraUseContinuityCameraDeviceType` for Continuity Camera on newer macOS versions and suggest forcing `cv2.CAP_AVFOUNDATION`. ([GitHub][2])

---

## 3) Proposed overall architecture (inputs/outputs + dependencies)

### High-level system graph

**Setup path**

1. `ReferenceImageSource` → (image file / capture) → `ReferenceNormalizer`
2. `ReferenceNormalizer` → normalized reference + multi-res pyramid → `ReferenceIndexer`
3. `ReferenceIndexer` → patch embeddings/features → `ReferenceIndexStore` (on disk)

**Runtime query path**

1. `CameraStream` → frame
2. `PieceSegmenter` → mask + piece crop
3. `PieceNormalizer` → interior-only normalized image + rotated variants
4. `CoarseMatcher` (embeddings) → top‑K candidate regions
5. `RefineMatcher` (SIFT/homography) → best region + transform (optional)
6. `ResultPresenter` → overlay on reference + confidence + alternatives

### Concrete module boundaries (implementable)

#### Core data types

* `ReferenceModel`

  * `ref_image: np.ndarray`
  * `ref_pyramid: list[np.ndarray]`
  * `ref_to_display_transform: np.ndarray` (if rectified)
  * `index: ReferenceIndex`
  * `metadata: dict` (piece count, estimated piece size, etc.)
* `PieceObservation`

  * `frame: np.ndarray`
  * `mask: np.ndarray` (uint8 0/255)
  * `piece_rgba: np.ndarray` (cropped, alpha)
  * `variants: list[PieceVariant]` (rotations)
* `PieceVariant`

  * `img: np.ndarray` (RGB)
  * `rotation_deg: float`
  * `embedding: np.ndarray | None`
  * `keypoints/descriptors: ... | None`
* `MatchCandidate`

  * `bbox_ref: (x, y, w, h)` in reference coordinates
  * `score: float`
  * `rotation_deg: float`
  * `method: Literal["clip","sift"]`
  * `debug: dict` (inlier count, etc.)

#### Interfaces (explicit dependencies)

* `CameraBackend`

  * `list_devices() -> list[CameraDevice]`
  * `open(device_id) -> CameraSession`

* `CameraSession`

  * `read() -> frame`
  * `close()`

* `PieceSegmenter`

  * `segment(frame) -> (mask, bbox)`
    Implementations:
  * `HSVBackgroundSegmenter` (MVP)
  * `SAMSegmenter` (optional fallback)

* `EmbeddingModel`

  * `encode(image_batch: list[np.ndarray]) -> np.ndarray` (N x D)
    Implementation:
  * `CLIPEmbeddingModel` (via open-source CLIP-compatible package)

* `ReferenceIndexer`

  * `build(reference_model) -> ReferenceIndex`
  * `save(index, path)`
  * `load(path)`

* `CoarseMatcher`

  * `match(piece_variants, reference_index, top_k) -> list[MatchCandidate]`

* `RefineMatcher`

  * `refine(piece_variant, candidate_region) -> MatchCandidate | None`

* `UI`

  * `display_reference(image)`
  * `display_live(frame, mask_preview)`
  * `display_result(candidates)`

### Dependency ordering

1. Camera integration can be built independently.
2. Reference ingestion/normalization must exist before matching.
3. Segmentation must exist before feature extraction.
4. Embedding model + indexer must exist before coarse matching.
5. Refinement depends on coarse candidates (or can run global, but expensive).
6. UI depends on all others, but you can start with CLI tests first.

---

## 4) Implementation plan (technical, specific, testable)

This plan is written so an agentic coding tool can execute it in one pass. It is biased toward an MVP that works reliably with a controlled background and a robust hybrid matcher.

### 4.1 Repo structure and tooling

**Language**: Python 3.11+ (fast iteration), OpenCV, PyTorch (for CLIP, optional SAM), PyQt6 (desktop UI) or a minimal Tkinter UI for MVP.

Suggested structure:

```
puzzle_locator/
  pyproject.toml
  README.md
  puzzle_locator/
    __init__.py
    app.py                 # UI entrypoint
    config.py
    camera/
      backend.py           # interfaces
      opencv_backend.py
      avfoundation_notes.md
    reference/
      normalize.py
      index.py
      storage.py
      patching.py
    piece/
      segment.py
      normalize.py
      geometry.py
    matching/
      coarse.py
      refine.py
      scoring.py
    ui/
      main_window.py
      widgets.py
      overlays.py
    util/
      image.py
      logging.py
      timing.py
  tests/
    test_factorization.py
    test_segmentation_synthetic.py
    test_matching_synthetic.py
    test_end_to_end_synthetic.py
  assets/
    synthetic_generators.py
```

### 4.2 Camera integration (macOS + iPhone)

#### Implementation tasks

1. Implement `OpenCVCameraBackend`:

   * `list_devices()` probes indices 0..N and collects device names if possible.
   * `open()` returns `cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)` by default on macOS.

2. Add Continuity Camera operational guidance in-app:

   * If no camera opens, show a diagnostics panel referencing:

     * Continuity Camera prerequisites (same Apple Account, Wi‑Fi/Bluetooth on, within 10m/30ft, etc.). ([Apple Support][1])
     * If packaged as an app bundle, macOS 15+ may require Info.plist keys like `NSCameraUseContinuityCameraDeviceType` (and standard `NSCameraUsageDescription`). ([GitHub][2])

3. “Capture still” logic:

   * Button/keyboard shortcut to snapshot current frame.
   * Optional auto-capture when the frame delta is below a threshold for T milliseconds (stability detection).

#### Tests

* Mock camera: implement a `FileCameraBackend` that yields frames from disk (fixtures) so all downstream tests can run without a real camera.

#### Error handling

* If `VideoCapture.isOpened()` fails: return structured error with suggestions.
* If frame is None: reconnect camera session and retry.

### 4.3 Reference ingestion and normalization

#### Implementation tasks

1. Load image from disk (PNG/JPG).
2. Provide manual crop tool in UI:

   * user drags rectangle; store crop.
3. Optional perspective rectify:

   * user clicks 4 corners → compute homography → warp to rectangle.
4. Build multi-resolution pyramid:

   * levels: [1.0, 0.5, 0.25] scales (configurable).

#### Tests

* Unit test that rectification produces expected image size given known corner points (synthetic).
* Regression test for deterministic output (hash of normalized reference for a fixed input).

#### Error handling

* Invalid crop (too small) → reject and ask user to reselect.
* Non-RGB images → convert properly.

### 4.4 Reference indexing (coarse retrieval)

You need a coarse retrieval index that maps from a piece to candidate locations.

#### Patch generation options

* **Option 1 (grid-based)**: ask for puzzle piece count (e.g., 1000). Factor into plausible (rows, cols) based on reference aspect ratio. Then each cell is a candidate region.
* **Option 2 (sliding window)**: stride-based scanning; heavier.

For an implement-in-one-attempt plan, grid-based is simpler.

#### Implementation tasks (grid-based)

1. Input:

   * `piece_count` (optional; if missing, fall back to a default grid like 40×25 if aspect ratio matches; allow user override).
2. Factorization helper:

   * compute all divisor pairs `(r,c)` where `r*c = piece_count`.
   * choose `(r,c)` minimizing `abs((c/r) - aspect_ratio)` and penalize extreme aspect mismatch.
3. Patch extraction:

   * For each cell `(r,c)`:

     * crop patch with small overlap margin (e.g., 10% cell size) to account for printing/placement differences.
     * store patch bbox in reference coordinates.
4. Embedding model:

   * Implement `CLIPEmbeddingModel` wrapper.
   * Precompute embeddings for each patch and for rotations [0, 90, 180, 270] if rotation handling is weak.
5. Storage:

   * Save `index.npz` containing:

     * `bboxes` (N×4),
     * `embeddings` (N×D) (and maybe rotations),
     * config metadata.

Open-source precedent: a puzzle solver repo explicitly describes using OpenCV + CLIP to output matching locations. ([GitHub][6])

#### Tests

* Synthetic index test:

  * Generate random image, split into grid, index patches, and confirm that each patch matches itself best (top‑1).
* Performance test:

  * For N≈1000 and D≈512, similarity computation should be <10ms on modern hardware; fail test if above threshold (configurable).

#### Error handling

* If CLIP model fails to load (missing torch, missing weights): fall back to a classical-only mode (SIFT global matching) and warn user.

### 4.5 Piece segmentation

#### MVP segmentation (controlled background)

Implement `HSVBackgroundSegmenter` inspired by standard colored-background approaches:

1. Convert frame BGR→HSV.
2. Threshold background color range (configurable presets: “green mat”, “blue mat”, “black mat”).
3. Invert mask to get “foreground”.
4. Morphological close/open; select largest connected component.
5. Output mask + bounding box.

This pattern is used in open-source puzzle piece extraction pipelines that assume a colored background (HSV threshold + contour extraction). ([GitHub][4])

#### Optional fallback: SAMSegmenter (uncontrolled background)

If mask quality is low:

1. Run SAM on the frame with a prompt:

   * automatic box prompt = central region or user-click point.
2. Take best mask by predicted IoU/stability (if exposed by API).
   SAM is open-source and provides prompt-based mask prediction APIs. ([GitHub][3])

#### Mask quality scoring (required)

Implement `score_mask(mask)`:

* area within [min_area, max_area] fraction of frame,
* single main component,
* contour complexity not degenerate.

If score < threshold → return error (“place piece on contrasting background” + show mask preview).

#### Tests

* Synthetic segmentation tests:

  * generate “piece” polygons on solid background, apply noise/blur, verify IoU > target threshold.
* Real fixtures tests:

  * include a few manually captured frames in `tests/fixtures/` (optional).

#### Error handling

* If no contours found: return a typed `SegmentationError`.
* If multiple large contours: choose the one nearest image center (piece is usually centered).

### 4.6 Piece normalization

#### Implementation tasks

1. Apply mask and crop bounding box.
2. Create RGBA with alpha from mask.
3. Border suppression:

   * erode mask by k pixels (k based on piece bbox size, e.g., 2–5% of min dimension).
4. Generate variants:

   * rotations at 0/90/180/270 (and optionally small angle search around them).
5. Resize to embedding input size (e.g., 224×224).
6. Optional photometric normalization:

   * convert to Lab, CLAHE on L, convert back.

#### Tests

* Ensure variants are correctly rotated and consistent shape.
* Ensure eroding does not erase piece (mask non-empty).

#### Error handling

* If eroded mask becomes empty, reduce erosion and retry.

### 4.7 Coarse matching (embedding search)

#### Implementation tasks

1. For each piece variant, compute embedding.
2. Similarity computation:

   * cosine similarity: normalize vectors and do dot product with precomputed patch embeddings.
3. Candidate selection:

   * choose best (patch_id, rotation) pairs.
   * return top‑K with scores and bboxes.

#### Confidence heuristics

* `confidence = top1_score - top2_score` (after normalization).
* If confidence < threshold: show top‑K and label “ambiguous”.

#### Tests

* Synthetic end-to-end:

  * take a patch from reference, paste onto background as a “piece”, run pipeline, expect correct patch_id in top‑1/top‑3.

### 4.8 Refinement matching (SIFT/FLANN + homography)

Use refinement only when it will improve accuracy and when there are enough features.

This is a known working approach in puzzle solvers (SIFT features, FLANN matching). ([GitHub][5])

#### Implementation tasks

1. For each candidate bbox, extract reference subimage region with margin.
2. Compute SIFT keypoints/descriptors on:

   * normalized piece variant (masked),
   * candidate reference region.
3. Descriptor matching:

   * FLANN kNN match (k=2),
   * Lowe ratio test (e.g., 0.75).
4. Homography:

   * `cv2.findHomography(..., RANSAC)`
   * compute inlier count/inlier ratio.
5. If inliers > threshold, accept refined candidate:

   * map piece corners into reference coordinates (polygon),
   * set refined score = f(inliers, reprojection error).

#### Tests

* Synthetic:

  * generate a piece patch with random perspective warp; ensure homography recovers approximate location.
* Negative:

  * random patch vs different region; ensure homography fails or inlier count below threshold.

#### Error handling

* If SIFT unavailable (build issues) or returns too few features:

  * skip refinement and keep coarse result.

### 4.9 UI/UX (macOS desktop app)

Given the constraints, a pragmatic UI is:

* Left: live camera view + mask preview overlay.
* Right: reference image view with overlay rectangle/polygon.
* Bottom: top‑K candidate list with scores; clicking a candidate highlights it.

Implementation tasks:

1. Implement `MainWindow` with states:

   * `NoProject` → load reference
   * `Indexing` → progress bar
   * `Ready` → camera + matching
2. Provide:

   * “Load Reference Image”
   * “Set Piece Count / Grid” (optional)
   * “Build Index”
   * “Start Camera”
   * “Capture Piece”
   * “Auto-capture” toggle
3. Debug overlays:

   * show segmentation mask,
   * show inlier matches count (if refinement enabled).

### 4.10 Packaging and macOS permissions (important)

If you want this to behave like a normal Mac app (and reduce Continuity Camera friction), plan to package a `.app` bundle and include:

* `NSCameraUsageDescription`
* On newer macOS versions, include `NSCameraUseContinuityCameraDeviceType` per observed OpenCV/macOS threads. ([GitHub][2])

Also document Continuity Camera prerequisites per Apple Support. ([Apple Support][1])

### 4.11 End-to-end verification protocol (what “done” means)

Define acceptance tests:

1. **Synthetic** (must pass in CI):

   * For a randomly generated image with a known grid (e.g., 20×15), simulate 200 random “pieces”.
   * Success criteria:

     * top‑1 accuracy ≥ 95% for textured images,
     * top‑3 accuracy ≥ 99%.

2. **Real puzzle pilot** (manual):

   * Capture reference from box art/poster.
   * Test 30 pieces across:

     * edge pieces,
     * high-texture interior,
     * low-texture interior.
   * Report:

     * top‑1 hit rate,
     * median pixel error of bbox center,
     * fraction flagged “ambiguous”.

3. **Robustness checks**:

   * Different lighting (warm vs cool),
   * Slight blur,
   * Partial occlusion by fingers.

---

## Practical recommendations to reduce complexity (high leverage)

1. **Use Desk View / overhead stable capture**: Continuity Camera supports Desk View in compatible apps and encourages mounting the phone; stable, top-down capture makes segmentation and scale consistency much easier. ([Apple Support][1])
2. **Use a dedicated matte background** (green/blue/black felt). This single choice can cut segmentation complexity by an order of magnitude (and is aligned with multiple open-source pipelines). ([GitHub][4])
3. **Always output top‑K** with confidence; do not force a single “answer” for low-information pieces.

---

## Summary of what to reuse vs build

* Reuse patterns from:

  * piece-in-puzzle finder architectures (Python server/UI and matching approach): ([GitHub][7])
  * template matching + GUI modularization: ([GitHub][8])
  * SIFT/FLANN matching pipelines: ([GitHub][5])
  * CLIP-based placement approaches: ([GitHub][6])
  * optional robust segmentation (SAM): ([GitHub][3])

* Build (project-specific glue):

  * macOS camera capture reliability layer + diagnostics,
  * reference indexing scheme (grid inference/factorization),
  * hybrid matcher + confidence logic,
  * end-to-end UI tailored to “scan a piece → show location”.

If you want, I can produce a stricter “agent spec” version of section 4 (with exact function signatures, config schema, and a step-by-step build order suitable for a single-shot coding agent).

[1]: https://support.apple.com/guide/mac-help/use-iphone-as-a-webcam-mchl77879b8a/mac "Use your iPhone as a webcam on Mac - Apple Support"
[2]: https://github.com/opencv/opencv/issues/26371 "macOS 15: cv2.VideoCapture Incompatibility with Continuity Camera · Issue #26371 · opencv/opencv · GitHub"
[3]: https://github.com/facebookresearch/segment-anything "GitHub - facebookresearch/segment-anything: The repository provides code for running inference with the SegmentAnything Model (SAM), links for downloading the trained model checkpoints, and example notebooks that show how to use the model."
[4]: https://github.com/kangzou-s/OpenCV-Jigsaw "GitHub - kangzou-s/OpenCV-Jigsaw"
[5]: https://github.com/davidlavy88/jigsawpuzzlesolver "GitHub - davidlavy88/jigsawpuzzlesolver: Jigsaw Puzzle solver using C++, SIFT and FLANN in OpenCV."
[6]: https://github.com/BertilBraun/Jigsaw-Puzzle-Solver "GitHub - BertilBraun/Jigsaw-Puzzle-Solver: Python and Flask-based jigsaw puzzle solver using OpenCV and CLIP for automated piece matching"
[7]: https://github.com/jasperslits/puzzlepiecefinder "GitHub - jasperslits/puzzlepiecefinder: Find a puzzle piece in a big puzzle"
[8]: https://github.com/tiagompita/puzzle-piece-finder "GitHub - tiagompita/puzzle-piece-finder: Computer vision system for solving jigsaw puzzles using advanced template matching algorithms"
[9]: https://github.com/Alya0/Jigsaw-Puzzle-Solver "GitHub - Alya0/Jigsaw-Puzzle-Solver: Jigsaw Puzzle Solver is project that uses advanced image processing and computer vision techniques to automate the solving of jigsaw puzzles."
