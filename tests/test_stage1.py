"""Stage 1 checks: API availability, blank-frame handling, bad-source error handling."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import mediapipe as mp
from detection.pose_detector import PoseDetector
from utils.helpers import VideoSourceError, open_video_source


def test_solutions_api_available():
    assert hasattr(mp, "solutions"), "Install mediapipe==0.10.21 (newer builds drop mp.solutions)"


def test_blank_frame_reports_no_person():
    with PoseDetector() as det:
        res = det.process(np.zeros((480, 640, 3), dtype=np.uint8))
    assert not res.detected and res.landmarks is None


def test_missing_video_raises():
    try:
        open_video_source("does_not_exist.mp4")
    except VideoSourceError:
        return
    raise AssertionError("expected VideoSourceError")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
