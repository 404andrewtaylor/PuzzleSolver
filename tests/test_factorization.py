"""Tests for grid factorization."""

import pytest
from puzzle_locator.reference.patching import factorize_piece_count


def test_factorize_simple():
    """Test factorization for simple cases."""
    rows, cols = factorize_piece_count(100, 1.0)  # Square aspect
    assert rows * cols == 100
    assert abs(cols / rows - 1.0) < 0.5  # Should be roughly square


def test_factorize_wide():
    """Test factorization for wide aspect ratio."""
    rows, cols = factorize_piece_count(1000, 2.0)  # Wide aspect
    assert rows * cols == 1000
    assert cols > rows  # Should be wider than tall


def test_factorize_tall():
    """Test factorization for tall aspect ratio."""
    rows, cols = factorize_piece_count(1000, 0.5)  # Tall aspect
    assert rows * cols == 1000
    assert rows > cols  # Should be taller than wide


def test_factorize_prime():
    """Test factorization for prime number."""
    # Prime numbers should still work (1 x prime)
    rows, cols = factorize_piece_count(97, 1.0)
    assert rows * cols == 97

