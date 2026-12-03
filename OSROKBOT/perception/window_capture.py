# gaming-agent-lab/OSROKBOT/perception/window_capture.py
import ctypes
from ctypes import wintypes
import platform
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import mss
import cv2

_DPI_AWARENESS_INITIALIZED = False


def enable_windows_dpi_awareness() -> None:
    """
    Prevents Windows 10/11 display scaling from shifting capture coordinates.
    Guarded with idempotency flag to prevent Win32 error on repeated calls.
    """
    global _DPI_AWARENESS_INITIALIZED
    if _DPI_AWARENESS_INITIALIZED:
        return

    if platform.system() == "Windows":
        try:
            # 2 = PROCESS_PER_MONITOR_DPI_AWARE
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
            _DPI_AWARENESS_INITIALIZED = True
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
                _DPI_AWARENESS_INITIALIZED = True
            except Exception:
                pass


class WindowCapture:
    """
    High-performance DPI-aware screen capture utility using MSS.
    Supports full monitor grabs, window-targeted grabs, and safe relative ROI slicing.
    """

    def __init__(self, monitor_index: int = 1):
        enable_windows_dpi_awareness()
        self.sct = mss.mss()
        self.monitor_index = monitor_index

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        self.close()

    def close(self) -> None:
        """Frees OS GDI handles allocated by MSS to prevent resource exhaustion."""
        if hasattr(self, "sct") and self.sct is not None:
            try:
                self.sct.close()
            except Exception:
                pass

    def _get_safe_monitor(self) -> Dict[str, int]:
        """Safely returns monitor geometry, guarding against IndexError."""
        monitors = self.sct.monitors
        if not monitors:
            raise RuntimeError("MSS detected no active display monitors.")

        # monitors[0] is virtual desktop (all screens); monitors[1] is primary
        if 0 <= self.monitor_index < len(monitors):
            return monitors[self.monitor_index]
        elif len(monitors) > 1:
            return monitors[1]
        return monitors[0]

    def grab_full_frame(self) -> np.ndarray:
        """Captures the active screen in contiguous BGR format for OpenCV."""
        monitor = self._get_safe_monitor()
        raw_shot = self.sct.grab(monitor)
        frame = np.array(raw_shot, dtype=np.uint8)
        # Convert BGRA buffer from MSS to BGR for OpenCV
        bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return np.ascontiguousarray(bgr)

    @staticmethod
    def foreground_client(title: str) -> tuple[int, dict[str, int]] | None:
        """Identify the foreground game and its client area in physical screen pixels."""
        if platform.system() != "Windows":
            raise RuntimeError("Game window capture requires Windows.")
        enable_windows_dpi_awareness()
        ui = ctypes.windll.user32
        ui.GetForegroundWindow.restype = wintypes.HWND
        ui.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
        ui.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
        ui.ClientToScreen.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))
        hwnd = ui.GetForegroundWindow()
        caption = ctypes.create_unicode_buffer(512)
        if not hwnd or not ui.GetWindowTextW(hwnd, caption, len(caption)) or caption.value != title:
            return None
        rect, origin = wintypes.RECT(), wintypes.POINT()
        if not ui.GetClientRect(hwnd, ctypes.byref(rect)) or not ui.ClientToScreen(hwnd, ctypes.byref(origin)):
            return None
        if rect.right <= 0 or rect.bottom <= 0:
            return None
        return hwnd, {"left": origin.x, "top": origin.y, "width": rect.right, "height": rect.bottom}

    def grab_client_rois(self, title: str, client: tuple[int, dict[str, int]], roi_map: dict) -> dict[str, np.ndarray]:
        if self.foreground_client(title) != client:
            raise RuntimeError("Game focus or window geometry changed before capture. Retry the reading.")
        bounds = client[1]
        frame = np.asarray(self.sct.grab(bounds))
        if self.foreground_client(title) != client:
            raise RuntimeError("Game focus or window geometry changed during capture. Retry the reading.")
        return self.slice_relative_rois(cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR), roi_map)

    @staticmethod
    def named_client(title: str) -> tuple[int, int, int]:
        if platform.system() != "Windows":
            raise RuntimeError("Named game window capture requires Windows.")
        enable_windows_dpi_awareness()
        ui = ctypes.windll.user32
        ui.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
        ui.FindWindowW.restype = wintypes.HWND
        ui.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
        ui.IsIconic.argtypes = ui.IsWindowVisible.argtypes = (wintypes.HWND,)
        hwnd = ui.FindWindowW(None, title)
        size = wintypes.RECT()
        if (not hwnd or ui.IsIconic(hwnd) or not ui.IsWindowVisible(hwnd)
                or not ui.GetClientRect(hwnd, ctypes.byref(size)) or min(size.right, size.bottom) <= 0):
            raise RuntimeError(f'Open or restore the "{title}" window and retry.')
        return hwnd, size.right, size.bottom

    @classmethod
    def sample_graphics_rois(cls, title, client, roi_map):
        """Sample three distinct compositor frames from this HWND, including when occluded."""
        from threading import Event
        from windows_capture import WindowsCapture

        hwnd, width, height = client
        completed = Event()
        frames = []
        errors = []
        capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False)

        @capture.event
        def on_frame_arrived(frame, control):
            try:
                if cls.named_client(title) != client:
                    raise RuntimeError("Game window changed during capture.")
                pixels = frame.frame_buffer
                if (frame.width, frame.height) != (width, height):
                    # WGC includes the title bar and visible frame in windowed mode.
                    bounds, origin = wintypes.RECT(), wintypes.POINT()
                    handle = wintypes.HWND(hwnd)
                    result = ctypes.windll.dwmapi.DwmGetWindowAttribute(
                        handle, 9, ctypes.byref(bounds), ctypes.sizeof(bounds)
                    )
                    if (result or not ctypes.windll.user32.ClientToScreen(handle, ctypes.byref(origin))
                            or (bounds.right - bounds.left, bounds.bottom - bounds.top) != (frame.width, frame.height)):
                        raise RuntimeError("Waiting for stable game window dimensions.")
                    x, y = origin.x - bounds.left, origin.y - bounds.top
                    if x < 0 or y < 0 or x + width > frame.width or y + height > frame.height:
                        raise RuntimeError("Game client falls outside the captured window.")
                    pixels = pixels[y:y + height, x:x + width]
                # Copy only the requested client regions before the native frame is released.
                frames.append(cls.slice_relative_rois(pixels[:, :, :3], roi_map))
            except Exception as exc:
                errors.append(exc)
            if len(frames) >= 3 or errors:
                control.stop()
                completed.set()

        @capture.event
        def on_closed():
            completed.set()

        session = capture.start_free_threaded()
        if not completed.wait(4):
            session.stop()
            raise RuntimeError("Timed out waiting for game frames. Restore the game window.")
        session.wait()
        if errors:
            raise RuntimeError(str(errors[0])) from errors[0]
        if len(frames) != 3 or cls.named_client(title) != client:
            raise RuntimeError("Game window changed before all three frames arrived.")
        return frames

    @classmethod
    def grab_named_rois(cls, title: str, client: tuple[int, int, int], roi_map: dict) -> dict[str, np.ndarray]:
        from PIL import ImageGrab

        if cls.named_client(title) != client:
            raise RuntimeError("Game window changed before capture. Retry the reading.")
        hwnd, width, height = client
        try:
            with ImageGrab.grab(window=hwnd) as image:
                if image.size != (width, height) or cls.named_client(title) != client:
                    raise RuntimeError("Game client dimensions changed or did not match the captured image.")
                frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        except TypeError as exc:
            raise RuntimeError("Named window capture requires Pillow 11.2.1 or newer. Rerun setup.ps1.") from exc
        except OSError as exc:
            raise RuntimeError(f"Windows could not capture the game window: {exc}") from exc
        return cls.slice_relative_rois(frame, roi_map)

    @staticmethod
    def slice_relative_rois(
        frame: Optional[np.ndarray], roi_map: Dict[str, Union[List[float], Tuple[float, ...]]]
    ) -> Dict[str, np.ndarray]:
        """
        Slices relative percentage boxes [x_min, y_min, x_max, y_max] from any frame.

        Safeguards:
        - Validates that frame is not None and not empty.
        - Clamps coordinates strictly within [0, width] and [0, height].
        - Returns contiguous array copies to prevent C-extension memory alignment errors.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            print("[WARN] WindowCapture.slice_relative_rois received an invalid or None frame.")
            return {}

        if not roi_map or not isinstance(roi_map, dict):
            return {}

        height, width = frame.shape[:2]
        crops: Dict[str, np.ndarray] = {}

        for name, coords in roi_map.items():
            if not coords or len(coords) < 4:
                print(f"[WARN] Skipping ROI '{name}': Expected 4 coordinates [x_min, y_min, x_max, y_max].")
                continue

            try:
                x_min = max(0, min(width - 1, int(float(coords[0]) * width)))
                y_min = max(0, min(height - 1, int(float(coords[1]) * height)))
                x_max = max(x_min + 1, min(width, int(float(coords[2]) * width)))
                y_max = max(y_min + 1, min(height, int(float(coords[3]) * height)))
            except (ValueError, TypeError) as exc:
                print(f"[WARN] Invalid coordinates for ROI '{name}': {coords} ({exc})")
                continue

            if x_max > x_min and y_max > y_min:
                # Return a contiguous memory copy so OpenCV/torch C-extensions do not fail
                crop_view = frame[y_min:y_max, x_min:x_max]
                crops[name] = np.ascontiguousarray(crop_view.copy())

        return crops
