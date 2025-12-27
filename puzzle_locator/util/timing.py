"""Performance timing utilities."""

import time
from contextlib import contextmanager
from typing import Optional


@contextmanager
def timer(description: str = "Operation", logger: Optional[object] = None):
    """Context manager for timing operations.

    Args:
        description: Description of the operation being timed
        logger: Optional logger instance for output

    Yields:
        None
    """
    start = time.time()
    try:
        yield
    finally:
        elapsed = time.time() - start
        message = f"{description}: {elapsed:.3f}s"
        if logger:
            logger.info(message)
        else:
            print(message)


def time_function(func):
    """Decorator to time function execution.

    Args:
        func: Function to time

    Returns:
        Wrapped function
    """
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"{func.__name__}: {elapsed:.3f}s")
        return result
    return wrapper

