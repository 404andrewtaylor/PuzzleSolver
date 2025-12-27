"""Camera backend interfaces."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class CameraDevice:
    """Represents a camera device."""

    id: int
    name: str


class CameraSession(ABC):
    """Abstract base class for camera sessions."""

    @abstractmethod
    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        """Read a frame from the camera.

        Returns:
            Tuple of (success, frame). Frame is None if read failed.
        """
        pass

    @abstractmethod
    def is_opened(self) -> bool:
        """Check if camera is opened and ready.

        Returns:
            True if camera is opened, False otherwise.
        """
        pass

    @abstractmethod
    def close(self) -> None:
        """Close the camera session."""
        pass

    @abstractmethod
    def set_resolution(self, width: int, height: int) -> bool:
        """Set camera resolution.

        Args:
            width: Frame width
            height: Frame height

        Returns:
            True if successful, False otherwise
        """
        pass


class CameraBackend(ABC):
    """Abstract base class for camera backends."""

    @abstractmethod
    def list_devices(self) -> list[CameraDevice]:
        """List available camera devices.

        Returns:
            List of available camera devices
        """
        pass

    @abstractmethod
    def open(self, device_id: int) -> Optional[CameraSession]:
        """Open a camera device.

        Args:
            device_id: Device ID to open

        Returns:
            CameraSession instance if successful, None otherwise
        """
        pass

