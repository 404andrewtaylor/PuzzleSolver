# Puzzle Locator

A lightweight macOS desktop application that helps solve jigsaw puzzles by matching individual pieces to their locations in a reference image using classical computer vision techniques.

## Features

- **Classical CV Matching**: Two-stage matching using template matching + ORB feature refinement
- **Controlled Capture**: Optimized for solid-color backgrounds (green/blue/black felt)
- **Lightweight**: No ML dependencies - uses only OpenCV, NumPy, and Tkinter
- **Top-K Results**: Returns multiple candidate locations with confidence scores
- **iPhone Camera Support**: Works with Continuity Camera on macOS

## Requirements

- Python 3.11+
- macOS (for Continuity Camera support)
- Controlled capture setup:
  - Solid matte background (green/blue/black felt recommended)
  - Overhead or near-overhead camera angle
  - Diffuse lighting, minimal glare
  - Piece centered in frame
  - Consistent camera distance

## Installation

1. Clone the repository
2. Create a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -e .
   ```

## Usage

1. Run the application:
   ```bash
   python -m puzzle_locator.app
   ```

2. Load a reference image (solved puzzle image)

3. Set up your capture environment:
   - Place piece on solid-color background
   - Position iPhone camera overhead
   - Ensure good lighting

4. Capture and match pieces:
   - Click "Start Camera" to begin live view
   - Click "Capture Piece" when piece is in frame
   - View top-K matching locations in the reference image

## Architecture

- **Coarse Matching**: Multi-scale template matching on gradient images
- **Refinement**: ORB keypoints + RANSAC homography for precise localization
- **Border Suppression**: Erodes piece mask to focus on interior texture
- **Gradient Domain**: Matches on Sobel gradient magnitude for lighting robustness

## Performance Targets

- Top-1 accuracy: 70-85% on textured puzzles
- Top-3 accuracy: 90-95%
- Matching time: <1-2 seconds per piece

## License

MIT

