"""Low-latency screen capture for live Balatro gameplay.

Uses the ``mss`` library to capture the **full desktop monitor** and then
crops to the Balatro window rect.  Capturing the whole monitor via DXGI
Desktop Duplication avoids the black-frame problem that occurs when
trying to read pixels directly from a hardware-accelerated game window.
"""

from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import Any

import numpy as np


class ScreenCapture:
    """Captures the Balatro game window at high frame rates."""

    def __init__(self, target_fps: int = 30) -> None:
        self._set_dpi_aware()
        self.target_fps = target_fps
        self._frame_interval = 1.0 / target_fps
        self._backend: Any = None
        self._window_rect: tuple[int, int, int, int] | None = None
        self._monitor: dict[str, int] | None = None

    def _ensure_backend(self) -> Any:
        """Lazily initialise the mss backend."""
        if self._backend is None:
            self._set_dpi_aware()
            import mss
            self._backend = mss.mss()
        return self._backend

    @staticmethod
    def _set_dpi_aware() -> None:
        """Make this process DPI-aware on Windows so pixel coordinates
        match the physical display resolution."""
        if platform.system() != "Windows":
            return
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
        except Exception:
            pass

    def find_game_window(self) -> tuple[int, int, int, int]:
        """Locate the Balatro game window and return ``(x, y, w, h)``.

        On Windows uses ``ctypes`` to enumerate windows.
        Falls back to full-screen capture if the window is not found.
        """
        system = platform.system()
        if system == "Windows":
            rect = self._find_window_win32("Balatro")
            if rect is not None:
                self._window_rect = rect
                return rect

        self._window_rect = (0, 0, 1920, 1080)
        return self._window_rect

    def _get_enclosing_monitor(self) -> dict[str, int]:
        """Return the ``mss`` monitor dict that contains the game window.

        Falls back to the primary monitor (index 1) if no match.
        """
        if self._monitor is not None:
            return self._monitor

        sct = self._ensure_backend()
        wx, wy, ww, wh = self._window_rect or (0, 0, 1920, 1080)
        wcx, wcy = wx + ww // 2, wy + wh // 2

        # monitors[0] is the virtual "all monitors" rect; skip it.
        for mon in sct.monitors[1:]:
            ml = mon["left"]
            mt = mon["top"]
            mr = ml + mon["width"]
            mb = mt + mon["height"]
            if ml <= wcx < mr and mt <= wcy < mb:
                self._monitor = mon
                return mon

        self._monitor = sct.monitors[1]
        return self._monitor

    def capture_frame(self) -> np.ndarray:
        """Capture and return the current game frame as a BGR numpy array.

        Always grabs the **full monitor** (which works for
        hardware-accelerated / DirectX windows) and then crops to the
        Balatro window rect.
        """
        sct = self._ensure_backend()

        if self._window_rect is None:
            self.find_game_window()

        mon = self._get_enclosing_monitor()
        img = sct.grab(mon)
        desktop = np.array(img, dtype=np.uint8)[:, :, :3]

        wx, wy, ww, wh = self._window_rect or (0, 0, 1920, 1080)
        ox = wx - mon["left"]
        oy = wy - mon["top"]

        dh, dw = desktop.shape[:2]
        x1 = max(0, ox)
        y1 = max(0, oy)
        x2 = min(dw, ox + ww)
        y2 = min(dh, oy + wh)

        return desktop[y1:y2, x1:x2]

    def capture_calibration_frame(self, output_path: str = "calibration.png") -> Path:
        """Capture a single frame and save it for region calibration."""
        import cv2

        frame = self.capture_frame()
        path = Path(output_path)
        cv2.imwrite(str(path), frame)
        return path

    # ------------------------------------------------------------------
    # Platform-specific helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_window_win32(title_substring: str) -> tuple[int, int, int, int] | None:
        """Search for a window containing *title_substring* on Windows.

        Uses GetClientRect + ClientToScreen to capture only the game
        content area, excluding the title bar and window borders.

        Prefers an exact title match (e.g. ``"Balatro"``) over
        substring matches (e.g. ``"balatro-agent - Cursor"``) to avoid
        accidentally capturing the IDE.
        """
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            exact: list[tuple[int, int, int, int]] = []
            partial: list[tuple[int, int, int, int]] = []

            def _cb(hwnd: int, _lp: Any) -> bool:
                if not user32.IsWindowVisible(hwnd):
                    return True
                length = user32.GetWindowTextLengthW(hwnd)
                if length == 0:
                    return True
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                title = buf.value
                if title_substring.lower() not in title.lower():
                    return True

                client = wintypes.RECT()
                user32.GetClientRect(hwnd, ctypes.byref(client))
                top_left = wintypes.POINT(client.left, client.top)
                user32.ClientToScreen(hwnd, ctypes.byref(top_left))
                w = client.right - client.left
                h = client.bottom - client.top
                if w < 100 or h < 100:
                    return True

                rect = (top_left.x, top_left.y, w, h)
                if title.lower() == title_substring.lower():
                    exact.append(rect)
                else:
                    partial.append(rect)
                return True

            enum_cb = ctypes.WINFUNCTYPE(
                ctypes.c_bool, wintypes.HWND, wintypes.LPARAM,
            )
            user32.EnumWindows(enum_cb(_cb), 0)
            if exact:
                return exact[0]
            if partial:
                return partial[0]
            return None
        except Exception:
            return None
