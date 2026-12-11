"""Stage 1: MediaPipe Pose wrapper.

Limitation (important): `mp.solutions.pose` is a SINGLE-person estimator. It returns at
most one skeleton per frame. Multi-person support (Stage 7) is therefore implemented by
detecting people first, cropping each, and running one Pose instance per tracked person.
"""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import mediapipe as mp

from config import DetectorConfig
from detection.model_manager import resolve_complexity

_mp_pose = mp.solutions.pose
_mp_draw = mp.solutions.drawing_utils
_mp_styles = mp.solutions.drawing_styles

NUM_LANDMARKS = 33


@dataclass
class PoseResult:
    """Landmarks of one person in one frame.

    landmarks: (33, 4) float array -> x, y in [0,1] image coordinates, z (relative depth),
               visibility in [0,1]. None if nobody was detected.
    """
    landmarks: Optional[np.ndarray]
    raw: object = None  # MediaPipe result, kept only for drawing

    @property
    def detected(self) -> bool:
        return self.landmarks is not None


class PoseDetector:
    def __init__(self, config: Optional[DetectorConfig] = None):
        self.config = config or DetectorConfig()
        self._pose = _mp_pose.Pose(
            static_image_mode=False,
            model_complexity=resolve_complexity(self.config.model_complexity,
                                                self.config.model_download_timeout_s),
            smooth_landmarks=self.config.smooth_landmarks,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )

    def process(self, frame_bgr: np.ndarray) -> PoseResult:
        """Run pose estimation on a BGR frame (as delivered by OpenCV)."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False  # lets MediaPipe avoid a copy
        result = self._pose.process(rgb)
        if not result.pose_landmarks:
            return PoseResult(landmarks=None)
        lm = np.array(
            [[p.x, p.y, p.z, p.visibility] for p in result.pose_landmarks.landmark],
            dtype=np.float32,
        )
        return PoseResult(landmarks=lm, raw=result)

    name = "MediaPipe Pose (single person)"

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int = 0) -> list:
        """Common detector interface: list of (33,4) landmark arrays (0 or 1 entries)."""
        res = self.process(frame_bgr)
        return [res.landmarks] if res.detected else []

    @staticmethod
    def draw(frame_bgr: np.ndarray, pose: PoseResult) -> np.ndarray:
        """Draw skeleton connections and keypoints in place and return the frame."""
        if pose.detected:
            _mp_draw.draw_landmarks(
                frame_bgr,
                pose.raw.pose_landmarks,
                _mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=_mp_styles.get_default_pose_landmarks_style(),
            )
        return frame_bgr

    def close(self) -> None:
        self._pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
