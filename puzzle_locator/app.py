"""Application entry point."""

import tkinter as tk
import argparse
import sys
from pathlib import Path
from .ui.main_window import MainWindow
from .util.logging import setup_logging

logger = setup_logging()


def main():
    """Main application entry point."""
    parser = argparse.ArgumentParser(description="Puzzle Locator - Find puzzle pieces in reference image")
    parser.add_argument(
        "--reference",
        type=str,
        default=None,
        help="Path to reference image (default: /Users/andrewtaylor/Downloads/PuzzleReference1.jpg)"
    )
    parser.add_argument(
        "--pieces",
        type=int,
        default=1000,
        help="Number of puzzle pieces (default: 1000)"
    )
    parser.add_argument(
        "--width",
        type=float,
        default=67.6,
        help="Finished puzzle width in cm (default: 67.6)"
    )
    parser.add_argument(
        "--height",
        type=float,
        default=48.9,
        help="Finished puzzle height in cm (default: 48.9)"
    )
    
    args = parser.parse_args()
    
    # Use default path if not provided or if provided path doesn't exist
    default_reference = "/Users/andrewtaylor/Downloads/PuzzleReference1.jpg"
    if args.reference is None:
        args.reference = default_reference
    elif not Path(args.reference).exists():
        print(f"Warning: Reference image not found: {args.reference}")
        print(f"Using default: {default_reference}")
        args.reference = default_reference
    
    print(f"Starting Puzzle Locator...")
    print(f"Reference image: {args.reference}")
    print(f"Puzzle info: {args.pieces} pieces, {args.width}×{args.height} cm")
    root = tk.Tk()
    print("Tkinter root window created")
    
    # Ensure window appears on top and is visible
    root.lift()
    root.attributes('-topmost', True)
    root.after_idle(root.attributes, '-topmost', False)
    
    app = MainWindow(root, preload_reference=args.reference, 
                    preload_pieces=args.pieces,
                    preload_width=args.width,
                    preload_height=args.height)
    print("Main window initialized")
    print("Starting main loop...")
    
    root.mainloop()
    print("Application closed")


if __name__ == "__main__":
    main()

