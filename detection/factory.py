"""Chooses the detector backend; falls back gracefully when the multi-person model is unavailable."""
from config import DetectorConfig
from detection.multi_pose_detector import HogCropDetector, LandmarkerDetector, ModelUnavailable
from detection.pose_detector import PoseDetector


def create_detector(multi_person: bool, cfg: DetectorConfig):
    if not multi_person:
        return PoseDetector(cfg)
    try:
        return LandmarkerDetector(cfg)
    except (ModelUnavailable, ImportError, AttributeError) as err:
        print(f"[WARN] {err}\n[WARN] Falling back to HOG + per-crop pose (weaker for seated people).")
        return HogCropDetector(cfg)
