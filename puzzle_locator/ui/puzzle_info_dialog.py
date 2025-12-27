"""Dialog for setting puzzle information."""

import tkinter as tk
from tkinter import ttk, messagebox
from typing import Optional, Tuple


class PuzzleInfoDialog:
    """Dialog to collect puzzle dimensions and piece count."""

    def __init__(self, parent, current_piece_count: Optional[int] = None,
                 current_width: Optional[float] = None,
                 current_height: Optional[float] = None):
        """Initialize dialog.

        Args:
            parent: Parent window
            current_piece_count: Current piece count if set
            current_width: Current width if set
            current_height: Current height if set
        """
        self.result = None

        # Create dialog window
        self.dialog = tk.Toplevel(parent)
        self.dialog.title("Set Puzzle Information")
        self.dialog.geometry("400x200")
        self.dialog.transient(parent)
        self.dialog.grab_set()

        # Main frame
        main_frame = ttk.Frame(self.dialog, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Piece count
        ttk.Label(main_frame, text="Number of Pieces:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.piece_count_var = tk.StringVar(value=str(current_piece_count) if current_piece_count else "")
        ttk.Entry(main_frame, textvariable=self.piece_count_var, width=20).grid(row=0, column=1, pady=5, padx=5)

        # Width
        ttk.Label(main_frame, text="Finished Width:").grid(row=1, column=0, sticky=tk.W, pady=5)
        width_frame = ttk.Frame(main_frame)
        width_frame.grid(row=1, column=1, pady=5, padx=5, sticky=tk.W)
        self.width_var = tk.StringVar(value=str(current_width) if current_width else "")
        ttk.Entry(width_frame, textvariable=self.width_var, width=15).pack(side=tk.LEFT)
        ttk.Label(width_frame, text="cm").pack(side=tk.LEFT, padx=5)

        # Height
        ttk.Label(main_frame, text="Finished Height:").grid(row=2, column=0, sticky=tk.W, pady=5)
        height_frame = ttk.Frame(main_frame)
        height_frame.grid(row=2, column=1, pady=5, padx=5, sticky=tk.W)
        self.height_var = tk.StringVar(value=str(current_height) if current_height else "")
        ttk.Entry(height_frame, textvariable=self.height_var, width=15).pack(side=tk.LEFT)
        ttk.Label(height_frame, text="cm").pack(side=tk.LEFT, padx=5)

        # Buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=3, column=0, columnspan=2, pady=20)

        ttk.Button(button_frame, text="OK", command=self._ok_clicked).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Cancel", command=self._cancel_clicked).pack(side=tk.LEFT, padx=5)

        # Focus on first entry
        self.dialog.bind('<Return>', lambda e: self._ok_clicked())
        self.dialog.bind('<Escape>', lambda e: self._cancel_clicked())

    def _ok_clicked(self):
        """Handle OK button click."""
        try:
            piece_count = int(self.piece_count_var.get())
            width = float(self.width_var.get())
            height = float(self.height_var.get())

            if piece_count <= 0:
                messagebox.showerror("Error", "Piece count must be positive")
                return

            if width <= 0 or height <= 0:
                messagebox.showerror("Error", "Dimensions must be positive")
                return

            self.result = (piece_count, width, height)
            self.dialog.destroy()
        except ValueError:
            messagebox.showerror("Error", "Please enter valid numbers")

    def _cancel_clicked(self):
        """Handle Cancel button click."""
        self.dialog.destroy()

    def get_result(self) -> Optional[Tuple[int, float, float]]:
        """Get the result (piece_count, width_cm, height_cm) or None if cancelled."""
        self.dialog.wait_window()
        return self.result

