"""Small shared helpers: FPS counter and video-source opening with error handling."""
import time
from collections import deque
from typing import Union

import cv2


class FPSCounter:
    """Moving-average FPS over the last `window` frames (smoother than 1/dt)."""

    def __init__(self, window: int = 30):
        self._stamps = deque(maxlen=window)

    def tick(self) -> float:
        self._stamps.append(time.perf_counter())
        if len(self._stamps) < 2:
            return 0.0
        elapsed = self._stamps[-1] - self._stamps[0]
        return (len(self._stamps) - 1) / elapsed if elapsed > 0 else 0.0


class VideoSourceError(RuntimeError):
    """Raised when a webcam or video file cannot be opened or read."""


def open_video_source(source: Union[int, str], width: int = 640, height: int = 480,
                      fourcc: str = "MJPG") -> cv2.VideoCapture:
    """Open a webcam index or a video file path; raise VideoSourceError on failure.

    On Windows, CAP_DSHOW opens webcams much faster than the default backend.
    """
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(source)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)  # fallback to default backend
        if cap.isOpened():
            if fourcc:                       # MJPG: far less USB bandwidth/latency than raw YUY2 on Windows
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # never queue old frames (lower latency)
    else:
        cap = cv2.VideoCapture(str(source))

    if not cap.isOpened():
        cap.release()
        kind = "webcam" if isinstance(source, int) else "video file"
        raise VideoSourceError(f"Cannot open {kind}: {source!r}")
    return cap


def fmt_seconds(seconds: float) -> str:
    """12.0 -> '12 s', 125 -> '2 min 5 s' (for session statistics)."""
    seconds = int(round(seconds))
    return f"{seconds} s" if seconds < 60 else f"{seconds // 60} min {seconds % 60} s"
