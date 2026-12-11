"""Guards MediaPipe's model download.

Only the "balanced" pose model (model_complexity=1) ships inside the pip package.  The "fast"
(0) and "accurate" (2) models are fetched from storage.googleapis.com the first time they are
used - with NO timeout, which can freeze the application on slow/blocked networks.  This module
checks for the file first, downloads it with a timeout, and falls back to complexity 1.
"""
import os
import urllib.request
from pathlib import Path

import mediapipe as mp

_ROOT = Path(mp.__file__).resolve().parent
_URL = "https://storage.googleapis.com/mediapipe-assets/"
_FILES = {0: "pose_landmark_lite.tflite", 2: "pose_landmark_heavy.tflite"}


def _model_path(complexity: int) -> Path:
    return _ROOT / "modules" / "pose_landmark" / _FILES[complexity]


def resolve_complexity(requested: int, timeout_s: float = 8.0) -> int:
    """Return `requested` if its model is available (downloading it if needed), else 1."""
    if requested not in _FILES:
        return 1
    path = _model_path(requested)
    if path.exists() and path.stat().st_size > 100_000:
        return requested
    part = Path(str(path) + ".part")
    try:
        print(f"[INFO] Downloading {_FILES[requested]} (timeout {timeout_s:.0f}s) ...")
        with urllib.request.urlopen(_URL + _FILES[requested], timeout=timeout_s) as resp, open(part, "wb") as out:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(part, path)
        return requested
    except Exception as err:
        part.unlink(missing_ok=True)
        print(f"[WARN] Model for complexity {requested} unavailable ({err}).\n"
              f"[WARN] Using complexity 1. To use it, download\n       {_URL + _FILES[requested]}\n"
              f"       and save it as {path}")
        return 1
