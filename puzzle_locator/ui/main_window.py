"""Main application window using Tkinter."""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import platform
from pathlib import Path
from typing import Optional, List
import threading

from ..camera.opencv_backend import get_default_backend
from ..camera.backend import CameraSession
from ..reference.normalize import ReferenceNormalizer, ReferenceModel
from ..reference.index import ReferenceIndexer
from ..piece.segment import HSVBackgroundSegmenter, SegmentationError
from ..piece.edge_segment import EdgeBasedSegmenter, GrabCutSegmenter
from ..piece.geometry import get_bounding_box
from ..piece.normalize import PieceNormalizer
from .puzzle_info_dialog import PuzzleInfoDialog
from ..matching.matcher import PieceMatcher
from ..matching.scoring import MatchCandidate, is_ambiguous
from ..config import config
from ..util.logging import setup_logging

logger = setup_logging()


class MainWindow:
    """Main application window."""

    def __init__(self, root: tk.Tk, preload_reference: Optional[str] = None,
                 preload_pieces: Optional[int] = None,
                 preload_width: Optional[float] = None,
                 preload_height: Optional[float] = None):
        """Initialize main window.

        Args:
            root: Tkinter root window
            preload_reference: Optional path to reference image to preload
            preload_pieces: Optional number of pieces to preload
            preload_width: Optional puzzle width in cm to preload
            preload_height: Optional puzzle height in cm to preload
        """
        self.root = root
        self.root.title("Puzzle Locator")
        self.root.geometry("1400x900")
        
        # Ensure window is visible on macOS
        self.root.deiconify()  # Show window if iconified
        self.root.lift()  # Bring to front
        self.root.focus_force()  # Force focus

        # Application state (lazy initialization to avoid blocking startup)
        self.camera_backend = None
        self.camera_session: Optional[CameraSession] = None
        self.reference_model: Optional[ReferenceModel] = None
        self.reference_index = None
        self.matcher = PieceMatcher()
        self.segmenter = HSVBackgroundSegmenter(background_color=config.background_color)
        self.segmenter_method = "hsv"  # "hsv", "edge", "grabcut"
        self.normalizer = PieceNormalizer()

        # UI state
        self.camera_running = False
        self.current_frame: Optional[np.ndarray] = None
        self.current_mask: Optional[np.ndarray] = None  # For real-time overlay
        self.current_matches: List[MatchCandidate] = []
        self.selected_candidate_idx = 0
        self.show_overlay = True  # Toggle for real-time overlay
        self.frame_skip_counter = 0  # Skip frames for faster overlay
        
        # Puzzle info
        self.puzzle_piece_count: Optional[int] = None
        self.puzzle_width_cm: Optional[float] = None
        self.puzzle_height_cm: Optional[float] = None
        self.estimated_piece_size_pixels: Optional[float] = None

        # Build UI
        self._build_ui()
        print("UI built successfully")

        # Refresh camera list
        self._refresh_cameras()

        # Start camera update loop first (so UI is responsive)
        self._update_camera()
        print("Camera update loop started")
        
        # Do preloading gradually after UI is ready
        self.root.after(500, lambda: self._preload_gradually(preload_reference, preload_pieces, preload_width, preload_height))

    def _build_ui(self):
        """Build the user interface."""
        # Menu bar
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)

        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Load Reference Image", command=self._load_reference)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)

        camera_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Camera", menu=camera_menu)
        camera_menu.add_command(label="Start Camera", command=self._start_camera)
        camera_menu.add_command(label="Stop Camera", command=self._stop_camera)
        camera_menu.add_separator()
        camera_menu.add_command(label="Capture Piece", command=self._capture_piece)

        # Main content area
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Left panel: Camera view
        left_frame = ttk.LabelFrame(main_frame, text="Camera View", padding="5")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        self.camera_label = ttk.Label(left_frame, text="Camera not started")
        self.camera_label.pack(fill=tk.BOTH, expand=True)

        # Camera selection
        camera_select_frame = ttk.Frame(left_frame)
        camera_select_frame.pack(fill=tk.X, pady=5)

        ttk.Label(camera_select_frame, text="Camera:").pack(side=tk.LEFT, padx=2)
        self.camera_var = tk.StringVar()
        self.camera_combo = ttk.Combobox(camera_select_frame, textvariable=self.camera_var, state="readonly", width=30)
        self.camera_combo.pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        self.camera_combo.bind("<<ComboboxSelected>>", self._on_camera_selected)

        ttk.Button(camera_select_frame, text="Refresh", command=self._refresh_cameras).pack(side=tk.LEFT, padx=2)
        ttk.Button(camera_select_frame, text="Deep Scan", command=self._deep_scan_cameras).pack(side=tk.LEFT, padx=2)

        # Camera controls
        camera_controls = ttk.Frame(left_frame)
        camera_controls.pack(fill=tk.X, pady=5)

        self.start_btn = ttk.Button(camera_controls, text="Start Camera", command=self._start_camera)
        self.start_btn.pack(side=tk.LEFT, padx=2)

        self.stop_btn = ttk.Button(camera_controls, text="Stop Camera", command=self._stop_camera, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=2)

        self.capture_btn = ttk.Button(camera_controls, text="Capture Piece", command=self._capture_piece, state=tk.DISABLED)
        self.capture_btn.pack(side=tk.LEFT, padx=2)

        # Overlay toggle
        self.overlay_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(camera_controls, text="Show Outline", variable=self.overlay_var, command=self._toggle_overlay).pack(side=tk.LEFT, padx=2)

        # Segmentation method selection
        seg_frame = ttk.Frame(left_frame)
        seg_frame.pack(fill=tk.X, pady=5)
        ttk.Label(seg_frame, text="Method:").pack(side=tk.LEFT, padx=2)
        self.seg_method_var = tk.StringVar(value="hsv")
        seg_methods = [("HSV Background", "hsv"), ("Edge Detection", "edge"), ("GrabCut", "grabcut")]
        for text, value in seg_methods:
            ttk.Radiobutton(seg_frame, text=text, variable=self.seg_method_var, value=value).pack(side=tk.LEFT, padx=2)

        # Right panel: Reference view
        right_frame = ttk.LabelFrame(main_frame, text="Reference Image", padding="5")
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        self.reference_label = ttk.Label(right_frame, text="No reference image loaded")
        self.reference_label.pack(fill=tk.BOTH, expand=True)

        # Reference controls
        ref_controls = ttk.Frame(right_frame)
        ref_controls.pack(fill=tk.X, pady=5)

        ttk.Button(ref_controls, text="Load Reference", command=self._load_reference).pack(side=tk.LEFT, padx=2)
        ttk.Button(ref_controls, text="Set Puzzle Info", command=self._set_puzzle_info).pack(side=tk.LEFT, padx=2)

        # Puzzle info display
        self.puzzle_info_label = ttk.Label(right_frame, text="No puzzle info set", foreground="gray")
        self.puzzle_info_label.pack(fill=tk.X, pady=2)

        # Bottom panel: Results
        results_frame = ttk.LabelFrame(main_frame, text="Match Results", padding="5")
        results_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=5, pady=5)

        self.results_text = tk.Text(results_frame, height=6, wrap=tk.WORD)
        self.results_text.pack(fill=tk.BOTH, expand=True)

        results_scroll = ttk.Scrollbar(results_frame, orient=tk.VERTICAL, command=self.results_text.yview)
        results_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_text.config(yscrollcommand=results_scroll.set)

    def _load_reference(self):
        """Load reference image from file dialog."""
        filepath = filedialog.askopenfilename(
            title="Select Reference Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.heic *.heif"),
                ("JPEG files", "*.jpg *.jpeg"),
                ("HEIC files", "*.heic *.heif"),
                ("PNG files", "*.png"),
                ("All files", "*.*")
            ]
        )
        if not filepath:
            return
        self._load_reference_file(filepath)

    def _load_reference_file(self, filepath: str):
        """Load reference image from file path."""
        try:
            normalizer = ReferenceNormalizer(pyramid_scales=config.pyramid_scales)
            image = normalizer.load_from_file(filepath)
            self.reference_model = normalizer.normalize(image)

            # Build index (optional - for now we'll use full image matching)
            indexer = ReferenceIndexer()
            # Use puzzle piece count if available, otherwise default to 1000
            piece_count = self.puzzle_piece_count if self.puzzle_piece_count else 1000
            self.reference_index = indexer.build(self.reference_model, piece_count=piece_count)

            logger.info(f"Loaded reference image: {filepath}")
            
            # Estimate piece size if puzzle info is set
            if self.puzzle_piece_count and self.puzzle_width_cm and self.puzzle_height_cm:
                self._update_piece_size_estimate()
            
            # Display reference image (skip during preload to avoid crash)
            try:
                if hasattr(self, '_load_reference'):  # Only display if called from dialog
                    self._update_reference_display()
                    messagebox.showinfo("Success", "Reference image loaded successfully")
                else:
                    # During preload, just set a text label
                    self.reference_label.config(text=f"Reference loaded: {Path(filepath).name}", foreground="green")
            except Exception as e:
                logger.error(f"Error displaying reference: {e}")
                # Don't crash - just log it

        except Exception as e:
            logger.error(f"Failed to load reference: {e}")
            if hasattr(self, '_load_reference'):  # Only show error if called from dialog
                messagebox.showerror("Error", f"Failed to load reference image: {e}")

    def _preload_gradually(self, preload_reference, preload_pieces, preload_width, preload_height):
        """Preload puzzle info and reference image gradually to avoid crashes."""
        # Step 1: Set puzzle info
        if preload_pieces and preload_width and preload_height:
            self.puzzle_piece_count = preload_pieces
            self.puzzle_width_cm = preload_width
            self.puzzle_height_cm = preload_height
            self._update_puzzle_info_display()
            logger.info(f"Preloaded puzzle info: {preload_pieces} pieces, {preload_width}x{preload_height} cm")
        
        # Step 2: Load reference image after a delay
        if preload_reference:
            import os
            if os.path.exists(preload_reference):
                self.root.after(1000, lambda: self._load_reference_slowly(preload_reference))
            else:
                logger.warning(f"Reference image not found: {preload_reference}")
    
    def _load_reference_slowly(self, filepath: str):
        """Load reference image slowly to avoid crashes."""
        try:
            logger.info(f"Loading reference image: {filepath}")
            normalizer = ReferenceNormalizer(pyramid_scales=config.pyramid_scales)
            image = normalizer.load_from_file(filepath)
            
            # Small delay before normalization
            self.root.after(100, lambda: self._normalize_reference_slowly(normalizer, image, filepath))
        except Exception as e:
            logger.error(f"Failed to load reference: {e}")
    
    def _normalize_reference_slowly(self, normalizer, image, filepath):
        """Normalize reference image slowly."""
        try:
            self.reference_model = normalizer.normalize(image)
            logger.info(f"Normalized reference image")
            
            # Small delay before indexing
            self.root.after(100, lambda: self._index_reference_slowly(filepath))
        except Exception as e:
            logger.error(f"Failed to normalize reference: {e}")
    
    def _index_reference_slowly(self, filepath):
        """Index reference image slowly."""
        try:
            indexer = ReferenceIndexer()
            piece_count = self.puzzle_piece_count if self.puzzle_piece_count else 1000
            self.reference_index = indexer.build(self.reference_model, piece_count=piece_count)
            logger.info(f"Indexed reference image")
            
            # Small delay before piece size estimate
            self.root.after(100, lambda: self._estimate_piece_size_slowly())
            
            # Update display after everything is done
            self.root.after(200, lambda: self._update_reference_display_safely(filepath))
        except Exception as e:
            logger.error(f"Failed to index reference: {e}")
    
    def _estimate_piece_size_slowly(self):
        """Estimate piece size slowly."""
        if self.puzzle_piece_count and self.puzzle_width_cm and self.puzzle_height_cm:
            self._update_piece_size_estimate()
    
    def _update_reference_display_safely(self, filepath):
        """Update reference display safely."""
        try:
            self.reference_label.config(text=f"Reference loaded: {Path(filepath).name}", foreground="green")
            # Don't try to display image during preload - too risky
        except Exception as e:
            logger.error(f"Error updating reference display: {e}")

    def _set_puzzle_info(self):
        """Open dialog to set puzzle information."""
        dialog = PuzzleInfoDialog(
            self.root,
            self.puzzle_piece_count,
            self.puzzle_width_cm,
            self.puzzle_height_cm
        )
        result = dialog.get_result()
        
        if result:
            self.puzzle_piece_count, self.puzzle_width_cm, self.puzzle_height_cm = result
            self._update_puzzle_info_display()
            
            # Update piece size estimate if reference is loaded
            if self.reference_model is not None:
                self._update_piece_size_estimate()
            
            logger.info(f"Set puzzle info: {self.puzzle_piece_count} pieces, "
                       f"{self.puzzle_width_cm}x{self.puzzle_height_cm} cm")

    def _update_puzzle_info_display(self):
        """Update the puzzle info label."""
        if self.puzzle_piece_count and self.puzzle_width_cm and self.puzzle_height_cm:
            text = f"{self.puzzle_piece_count} pieces, {self.puzzle_width_cm}×{self.puzzle_height_cm} cm"
            if self.estimated_piece_size_pixels:
                text += f" (~{self.estimated_piece_size_pixels:.0f} px/piece)"
            self.puzzle_info_label.config(text=text, foreground="black")
        else:
            self.puzzle_info_label.config(text="No puzzle info set", foreground="gray")

    def _update_piece_size_estimate(self):
        """Estimate piece size in pixels based on puzzle dimensions."""
        if not (self.reference_model and self.puzzle_piece_count and 
                self.puzzle_width_cm and self.puzzle_height_cm):
            return

        # Get reference image dimensions
        ref_h, ref_w = self.reference_model.ref_image.shape[:2]
        
        # Calculate area per piece in cm²
        puzzle_area_cm2 = self.puzzle_width_cm * self.puzzle_height_cm
        piece_area_cm2 = puzzle_area_cm2 / self.puzzle_piece_count
        
        # Estimate piece size in pixels (assuming reference image represents full puzzle)
        # Calculate scale factor: reference pixels per cm
        ref_pixels_per_cm = (ref_w / self.puzzle_width_cm + ref_h / self.puzzle_height_cm) / 2
        
        # Piece size in pixels (assuming roughly square pieces)
        piece_size_cm = (piece_area_cm2 ** 0.5)
        self.estimated_piece_size_pixels = piece_size_cm * ref_pixels_per_cm
        
        self._update_puzzle_info_display()
        logger.info(f"Estimated piece size: {self.estimated_piece_size_pixels:.1f} pixels")

    def _update_reference_display(self):
        """Update reference image display."""
        if self.reference_model is None:
            return

        try:
            # Create display image with overlay
            display_img = self.reference_model.ref_image.copy()

            # Draw match overlays if available
            if self.current_matches and self.selected_candidate_idx < len(self.current_matches):
                candidate = self.current_matches[self.selected_candidate_idx]
                x, y, w, h = candidate.bbox_ref

                # Draw bounding box
                cv2.rectangle(display_img, (x, y), (x + w, y + h), (0, 255, 0), 3)

                # Draw confidence text
                conf_text = f"Conf: {candidate.confidence:.2f}"
                cv2.putText(display_img, conf_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Convert to PIL and display (with error handling)
            display_img_rgb = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
            display_img_pil = Image.fromarray(display_img_rgb)
            display_img_pil = display_img_pil.resize((600, 400), Image.Resampling.LANCZOS)

            photo = ImageTk.PhotoImage(display_img_pil)
            self.reference_label.config(image=photo, text="")
            self.reference_label.image = photo  # Keep a reference
        except Exception as e:
            logger.error(f"Error displaying reference image: {e}")
            # Fallback to text if image display fails
            self.reference_label.config(text="Reference loaded (display error)", foreground="orange")

    def _refresh_cameras(self):
        """Refresh the list of available cameras."""
        if self.camera_backend is None:
            self.camera_backend = get_default_backend()

        devices = self.camera_backend.list_devices()
        device_names = [f"{d.name} (ID: {d.id})" for d in devices]
        self.camera_combo['values'] = device_names

        if devices:
            self.camera_combo.current(0)
            logger.info(f"Found {len(devices)} camera(s)")
            
            # Check if Continuity Camera is missing
            has_continuity = any("iPhone" in d.name or "Continuity" in d.name for d in devices)
            if not has_continuity and platform.system() == "Darwin":
                # Show helpful message in UI
                message = (
                    "Continuity Camera not detected.\n\n"
                    "To connect your iPhone camera:\n"
                    "1. Ensure iPhone is nearby (within 10m/30ft)\n"
                    "2. Both devices signed into same Apple ID\n"
                    "3. Wi-Fi and Bluetooth enabled\n"
                    "4. iPhone unlocked\n"
                    "5. Try 'Deep Scan' button or reconnect iPhone"
                )
                # Don't show as error, just log it
                logger.info(message)
        else:
            self.camera_combo.set("No cameras found")
            logger.warning("No cameras found")

    def _deep_scan_cameras(self):
        """Perform a deeper scan for cameras, waiting longer for Continuity Camera."""
        import time
        
        self.camera_combo.set("Scanning...")
        self.root.update()
        
        # Wait a moment - Continuity Camera sometimes takes time to appear
        time.sleep(1)
        
        if self.camera_backend is None:
            self.camera_backend = get_default_backend()

        # Try scanning multiple times
        all_devices = []
        for attempt in range(3):
            devices = self.camera_backend.list_devices()
            for device in devices:
                if device not in all_devices:
                    all_devices.append(device)
            if attempt < 2:
                time.sleep(0.5)
        
        device_names = [f"{d.name} (ID: {d.id})" for d in all_devices]
        self.camera_combo['values'] = device_names

        if all_devices:
            self.camera_combo.current(0)
            logger.info(f"Deep scan found {len(all_devices)} camera(s)")
            
            has_continuity = any("iPhone" in d.name or "Continuity" in d.name for d in all_devices)
            if has_continuity:
                messagebox.showinfo("Success", "Continuity Camera detected!")
            elif platform.system() == "Darwin":
                messagebox.showinfo(
                    "Camera Scan Complete",
                    f"Found {len(all_devices)} camera(s), but Continuity Camera not detected.\n\n"
                    "Make sure your iPhone is:\n"
                    "- Nearby and unlocked\n"
                    "- Connected to same Wi-Fi\n"
                    "- Signed into same Apple ID\n\n"
                    "Try opening Control Center on iPhone and enabling Continuity Camera."
                )
        else:
            self.camera_combo.set("No cameras found")
            messagebox.showerror("Error", "No cameras found. Check camera permissions.")

    def _on_camera_selected(self, event=None):
        """Handle camera selection change."""
        # If camera is running, restart with new selection
        if self.camera_running:
            self._stop_camera()
            self._start_camera()

    def _start_camera(self):
        """Start camera capture."""
        if self.camera_session is not None:
            return

        # Lazy initialize camera backend
        if self.camera_backend is None:
            self.camera_backend = get_default_backend()

        # Get selected camera
        selected = self.camera_var.get()
        if not selected:
            messagebox.showerror("Error", "Please select a camera")
            return

        # Extract device ID from selection string "Camera Name (ID: X)"
        try:
            device_id = int(selected.split("ID: ")[1].rstrip(")"))
        except (IndexError, ValueError):
            messagebox.showerror("Error", "Invalid camera selection")
            return

        self.camera_session = self.camera_backend.open(device_id)
        if self.camera_session is None:
            messagebox.showerror("Error", "Failed to open camera")
            return

        self.camera_session.set_resolution(config.frame_width, config.frame_height)
        self.camera_running = True

        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.capture_btn.config(state=tk.NORMAL)
        self.camera_combo.config(state=tk.DISABLED)

        logger.info(f"Camera started: {selected}")

    def _toggle_overlay(self):
        """Toggle real-time overlay display."""
        self.show_overlay = self.overlay_var.get()

    def _stop_camera(self):
        """Stop camera capture."""
        self.camera_running = False
        if self.camera_session is not None:
            self.camera_session.close()
            self.camera_session = None

        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.capture_btn.config(state=tk.DISABLED)
        self.camera_combo.config(state="readonly")

        self.camera_label.config(image="", text="Camera stopped")
        self.current_mask = None
        logger.info("Camera stopped")

    def _update_camera(self):
        """Update camera display (called periodically)."""
        if self.camera_running and self.camera_session is not None:
            success, frame = self.camera_session.read()
            if success and frame is not None:
                self.current_frame = frame

                # Fast real-time overlay - use edge detection and skip frames
                display_frame = frame.copy()
                
                # Check if overlay should be shown
                show_overlay_now = self.overlay_var.get() if hasattr(self, 'overlay_var') else True
                
                # Only segment every 3rd frame for speed (still looks smooth at 20 FPS)
                should_segment = (self.frame_skip_counter % 3 == 0) if show_overlay_now else False
                self.frame_skip_counter += 1
                
                if should_segment:
                    try:
                        # Always use edge detection for overlay - it's fastest
                        edge_segmenter = EdgeBasedSegmenter()
                        mask, bbox = edge_segmenter.segment(frame)
                        
                        if mask is not None:
                            self.current_mask = mask

                            # Draw mask outline on frame - MAKE IT VISIBLE!
                            # Find contours
                            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            if contours:
                                # Draw largest contour - THICK GREEN LINE
                                largest_contour = max(contours, key=cv2.contourArea)
                                cv2.drawContours(display_frame, [largest_contour], -1, (0, 255, 0), 5)

                                # Draw bounding box - THICK BLUE LINE
                                x, y, w, h = bbox
                                cv2.rectangle(display_frame, (x, y), (x + w, y + h), (255, 0, 0), 4)

                                # Add text - BIG AND VISIBLE
                                text_y = max(y - 15, 30)
                                cv2.putText(display_frame, "PIECE DETECTED", (x, text_y),
                                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
                    except (SegmentationError, Exception):
                        # Fail silently for overlay - don't slow down with error drawing
                        self.current_mask = None
                
                # Reuse last mask if we skipped this frame (for smooth overlay)
                elif show_overlay_now and self.current_mask is not None:
                    try:
                        contours, _ = cv2.findContours(self.current_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if contours:
                            largest_contour = max(contours, key=cv2.contourArea)
                            cv2.drawContours(display_frame, [largest_contour], -1, (0, 255, 0), 5)
                            x, y, w, h = get_bounding_box(self.current_mask)
                            if x is not None:
                                cv2.rectangle(display_frame, (x, y), (x + w, y + h), (255, 0, 0), 4)
                                cv2.putText(display_frame, "PIECE DETECTED", (x, max(y - 15, 30)),
                                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
                    except Exception:
                        pass

                # Convert to RGB for display
                frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                frame_pil = frame_pil.resize((600, 400), Image.Resampling.LANCZOS)

                photo = ImageTk.PhotoImage(frame_pil)
                self.camera_label.config(image=photo, text="")
                self.camera_label.image = photo  # Keep a reference

        # Schedule next update - fast for responsive overlay
        self.root.after(33, self._update_camera)  # ~30 FPS (fast enough, not too heavy)

    def _capture_piece(self):
        """Capture current frame and match piece."""
        if self.current_frame is None:
            messagebox.showwarning("Warning", "No frame available")
            return

        if self.reference_model is None:
            messagebox.showwarning("Warning", "Please load a reference image first")
            return

        try:
            # Get selected segmentation method
            method = self.seg_method_var.get()
            
            # Segment piece using selected method
            if method == "edge":
                edge_segmenter = EdgeBasedSegmenter()
                mask, bbox = edge_segmenter.segment(self.current_frame)
            elif method == "grabcut":
                grabcut_segmenter = GrabCutSegmenter()
                mask, bbox = grabcut_segmenter.segment(self.current_frame)
            else:  # hsv
                mask, bbox = self.segmenter.segment(self.current_frame)

            # Normalize piece
            piece_obs = self.normalizer.normalize(self.current_frame, mask, bbox)

            # Match piece (with piece size filtering if available)
            matches = self.matcher.match(
                piece_obs,
                self.reference_model,
                estimated_piece_size_pixels=self.estimated_piece_size_pixels
            )

            self.current_matches = matches
            self.selected_candidate_idx = 0

            # Update displays
            self._update_reference_display()
            self._update_results_display()

            logger.info(f"Matched piece: {len(matches)} candidates found")

        except SegmentationError as e:
            messagebox.showerror("Segmentation Error", str(e))
        except Exception as e:
            logger.error(f"Error during matching: {e}", exc_info=True)
            messagebox.showerror("Error", f"Matching failed: {e}")

    def _update_results_display(self):
        """Update results text display."""
        self.results_text.delete(1.0, tk.END)

        if not self.current_matches:
            self.results_text.insert(tk.END, "No matches found")
            return

        ambiguous = is_ambiguous(self.current_matches, config.confidence_threshold)

        if ambiguous:
            self.results_text.insert(tk.END, "⚠ Ambiguous match - multiple candidates:\n\n")
        else:
            self.results_text.insert(tk.END, "✓ High confidence match:\n\n")

        for i, candidate in enumerate(self.current_matches):
            x, y, w, h = candidate.bbox_ref
            marker = "→" if i == self.selected_candidate_idx else " "
            self.results_text.insert(
                tk.END,
                f"{marker} {i+1}. BBox: ({x}, {y}, {w}, {h}) | "
                f"Rotation: {candidate.rotation_deg:.0f}° | "
                f"Score: {candidate.score:.3f} | "
                f"Confidence: {candidate.confidence:.2f} | "
                f"Inliers: {candidate.inliers}\n"
            )

