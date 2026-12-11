"""Webcam capture in its own thread.

`cap.read()` blocks until the camera delivers a frame (~33 ms at 30 FPS).  When capture and pose
estimation share one thread the two waits ADD UP.  Here a background thread keeps reading, and the
analysis thread always takes the NEWEST frame (older ones are dropped), so capture overlaps with
inference and latency stays low.
"""
import threading
import time
from typing import Optional, Tuple

import numpy as np


class FrameGrabber(threading.Thread):
    def __init__(self, cap):
        super().__init__(daemon=True)
        self._cap = cap
        self._cond = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._seq = 0
        self._stop_evt = threading.Event()
        self.failures = 0                          # consecutive failed reads

    def run(self) -> None:
        while not self._stop_evt.is_set():
            ok, frame = self._cap.read()
            if not ok:
                self.failures += 1
                time.sleep(0.01)
                continue
            self.failures = 0
            with self._cond:
                self._frame, self._seq = frame, self._seq + 1
                self._cond.notify_all()

    def wait_new(self, last_seq: int, timeout: float = 0.5) -> Tuple[int, Optional[np.ndarray]]:
        """Block until a frame newer than `last_seq` exists; (last_seq, None) on timeout."""
        with self._cond:
            if self._seq <= last_seq:
                self._cond.wait(timeout)
            if self._seq <= last_seq:
                return last_seq, None
            return self._seq, self._frame

    def stop(self) -> None:
        self._stop_evt.set()
