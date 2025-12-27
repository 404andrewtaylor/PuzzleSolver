"""OpenCV-based camera backend implementation."""

import platform
import cv2
import numpy as np
import subprocess
import re
from typing import Optional

from .backend import CameraBackend, CameraSession, CameraDevice


class OpenCVCameraSession(CameraSession):
    """OpenCV camera session implementation."""

    def __init__(self, device_id: int, backend: int = None):
        """Initialize camera session.

        Args:
            device_id: Camera device index
            backend: OpenCV backend (defaults to AVFoundation on macOS)
        """
        self.device_id = device_id
        if backend is None and platform.system() == "Darwin":
            # Force AVFoundation on macOS for Continuity Camera support
            backend = cv2.CAP_AVFOUNDATION
        elif backend is None:
            backend = cv2.CAP_ANY

        self.cap = cv2.VideoCapture(device_id, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {device_id}")

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        """Read a frame from the camera."""
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return False, None
        return True, frame

    def is_opened(self) -> bool:
        """Check if camera is opened."""
        return self.cap.isOpened()

    def close(self) -> None:
        """Close the camera session."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def set_resolution(self, width: int, height: int) -> bool:
        """Set camera resolution."""
        if not self.is_opened():
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return True


class OpenCVCameraBackend(CameraBackend):
    """OpenCV camera backend implementation."""

    def __init__(self):
        """Initialize OpenCV camera backend."""
        self._devices_cache: Optional[list[CameraDevice]] = None

    def list_devices(self) -> list[CameraDevice]:
        """List available camera devices by probing indices."""
        devices = []
        max_probe = 10  # Probe up to 10 devices

        # Use AVFoundation on macOS for Continuity Camera support
        backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY

        # On macOS, try to get device names from system
        system_cameras = {}
        if platform.system() == "Darwin":
            try:
                # Use system_profiler to get camera names
                result = subprocess.run(
                    ["system_profiler", "SPCameraDataType"],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                if result.returncode == 0:
                    # Parse camera names from output
                    lines = result.stdout.split('\n')
                    current_camera = None
                    for line in result.stdout.split('\n'):
                        # Look for camera names
                        if 'Camera' in line or 'iPhone' in line or 'Continuity' in line:
                            # Extract camera name
                            match = re.search(r':\s*(.+?)(?:\s*\(|$)', line)
                            if match:
                                name = match.group(1).strip()
                                if name and name not in system_cameras.values():
                                    # Assign to next available index
                                    idx = len(system_cameras)
                                    system_cameras[idx] = name
            except Exception:
                pass  # Fall back to probing

        # Probe for available cameras - try multiple times to catch Continuity Camera
        # Continuity Camera might appear/disappear, so we probe more carefully
        for i in range(max_probe):
            try:
                # Try with the appropriate backend
                cap = cv2.VideoCapture(i, backend)
                if cap.isOpened():
                    # Try to read a few frames to verify it's actually working
                    # Some cameras take a moment to initialize
                    ret = False
                    for attempt in range(3):
                        ret, _ = cap.read()
                        if ret:
                            break
                    
                    if ret:
                        # Get device name
                        name = system_cameras.get(i, f"Camera {i}")
                        
                        # If we don't have a system name, try to infer from behavior
                        if name == f"Camera {i}":
                            if platform.system() == "Darwin":
                                # On macOS, index 0 is usually built-in, 1+ might be Continuity Camera
                                if i == 0:
                                    name = "Built-in Camera"
                                else:
                                    # Could be Continuity Camera - check resolution hints
                                    # Continuity Camera often has different resolutions
                                    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                                    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                                    
                                    # Continuity Camera often has high resolution
                                    if width > 1920 or height > 1080:
                                        name = f"Continuity Camera / iPhone (ID: {i})"
                                    else:
                                        name = f"Camera {i}"
                        
                        devices.append(CameraDevice(id=i, name=name))
                cap.release()
            except Exception:
                # Skip devices that fail to open
                continue

        # If we found cameras but Continuity Camera isn't explicitly named, 
        # check if any camera beyond index 0 might be it
        if len(devices) > 1 and platform.system() == "Darwin":
            for device in devices:
                if device.id > 0 and "Continuity" not in device.name and "iPhone" not in device.name:
                    # This might be Continuity Camera - rename it
                    device.name = f"Continuity Camera / iPhone (ID: {device.id})"

        return devices

    def open(self, device_id: int) -> Optional[CameraSession]:
        """Open a camera device."""
        try:
            return OpenCVCameraSession(device_id)
        except Exception as e:
            print(f"Failed to open camera {device_id}: {e}")
            return None


def get_default_backend() -> CameraBackend:
    """Get the default camera backend for the current platform."""
    return OpenCVCameraBackend()

