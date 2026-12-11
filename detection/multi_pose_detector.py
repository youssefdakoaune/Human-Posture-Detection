"""Stage 7: multi-person pose backends.

WHY: `mp.solutions.pose` (the legacy API required by the assignment) only ever returns ONE
skeleton per frame, so it cannot see several people.  Two alternatives are provided:

1. LandmarkerDetector - MediaPipe Tasks `PoseLandmarker` with num_poses=N.  Same landmark
   model family, natively multi-person.  Needs the small model file `pose_landmarker_lite.task`
   (~6 MB), downloaded automatically on first use into data/.
2. HogCropDetector - offline fallback: OpenCV HOG person detector finds people, then the
   single-person `mp.solutions.pose` runs on each crop.  Works without downloads but HOG is
   weaker (best for upright, fully visible people; poor for seated / partly visible people).

Both return a list of (33,4) arrays in normalised full-frame image coordinates.
"""
import urllib.request
from pathlib import Path
from typing import List

import cv2
import mediapipe as mp
import numpy as np

from config import MODEL_PATH, DetectorConfig
from detection.model_manager import resolve_complexity
from detection.person_tracker import iou, landmarks_bbox

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")


class ModelUnavailable(RuntimeError):
    pass


def ensure_model(path: Path = MODEL_PATH, timeout_s: float = 8.0) -> Path:
    """Return the model file, downloading it once.  Gives up after `timeout_s` seconds so the
    application never hangs (e.g. when the model host is blocked).  You can also place the
    file manually at data/pose_landmarker_lite.task (download it in a browser from MODEL_URL)."""
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(path) + ".part")
    try:
        print(f"[INFO] Downloading pose model to {path} ...")
        with urllib.request.urlopen(MODEL_URL, timeout=timeout_s) as resp, open(part, "wb") as out:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
        part.replace(path)
    except Exception as err:   # no internet, firewall, timeout ...
        part.unlink(missing_ok=True)
        raise ModelUnavailable(f"Could not download the multi-person model (timeout {timeout_s:.0f}s): {err}") from err
    return path


class LandmarkerDetector:
    name = "MediaPipe PoseLandmarker (multi-person)"

    def __init__(self, cfg: DetectorConfig, model_path: Path = MODEL_PATH):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        model = ensure_model(model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=cfg.max_people,
            min_pose_detection_confidence=cfg.min_detection_confidence,
            min_pose_presence_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence)
        try:
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
        except Exception as err:
            raise ModelUnavailable(f"PoseLandmarker could not start: {err}") from err
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> List[np.ndarray]:
        timestamp_ms = max(timestamp_ms, self._last_ts + 1)     # must strictly increase
        self._last_ts = timestamp_ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
        return [np.array([[p.x, p.y, p.z, p.visibility] for p in person], dtype=np.float32)
                for person in result.pose_landmarks]

    def close(self) -> None:
        self._landmarker.close()


class HogCropDetector:
    name = "HOG person detector + MediaPipe Pose per crop (fallback)"

    def __init__(self, cfg: DetectorConfig):
        self.cfg = cfg
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self._pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=resolve_complexity(min(cfg.model_complexity, 1)),
                                            min_detection_confidence=cfg.min_detection_confidence)
        self._boxes: List[np.ndarray] = []      # pixel boxes x1,y1,x2,y2
        self._n = 0

    def _scan(self, frame) -> List[np.ndarray]:
        rects, weights = self._hog.detectMultiScale(frame, winStride=(8, 8), padding=(8, 8), scale=1.07)
        boxes = [np.array([x, y, x + w, y + h], dtype=float)
                 for (x, y, w, h), wt in zip(rects, np.ravel(weights)) if wt > 0.5]
        boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
        kept: List[np.ndarray] = []
        for b in boxes:
            if all(iou(b, k) < 0.4 for k in kept):
                kept.append(b)
        return kept

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> List[np.ndarray]:
        H, W = frame_bgr.shape[:2]
        if self._n % self.cfg.hog_interval == 0:
            for b in self._scan(frame_bgr):                       # add people not yet followed
                if all(iou(b, k) < 0.3 for k in self._boxes):
                    self._boxes.append(b)
        self._n += 1
        results, new_boxes = [], []
        for x1, y1, x2, y2 in self._boxes[: self.cfg.max_people]:
            px, py = 0.15 * (x2 - x1), 0.1 * (y2 - y1)
            x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
            x2, y2 = int(min(W, x2 + px)), int(min(H, y2 + py))
            if x2 - x1 < 30 or y2 - y1 < 60:
                continue
            res = self._pose.process(cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
            if not res.pose_landmarks:
                continue
            lm = np.array([[p.x, p.y, p.z, p.visibility] for p in res.pose_landmarks.landmark], dtype=np.float32)
            lm[:, 0] = (x1 + lm[:, 0] * (x2 - x1)) / W        # crop -> full-frame coordinates
            lm[:, 1] = (y1 + lm[:, 1] * (y2 - y1)) / H
            results.append(lm)
            box = landmarks_bbox(lm)
            if box is not None:                               # follow the person between HOG scans
                new_boxes.append(np.array([box[0] * W, box[1] * H, box[2] * W, box[3] * H]))
        self._boxes = new_boxes
        return results

    def close(self) -> None:
        self._pose.close()
