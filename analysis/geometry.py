"""Stage 2: landmark indices, coordinate normalisation and angle helpers.

Coordinate systems
------------------
* MediaPipe returns x, y in [0,1] relative to the frame width / height separately, which
  distorts angles on non-square frames.  `to_metric` multiplies x by (width/height) so that
  both axes use "frame-height" units and angles are correct.
* `normalize` then makes the pose independent of camera distance and position:
  origin = mid-hip, unit = torso length (mid-shoulder to mid-hip).  Image y points DOWN.
"""
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import numpy as np


class LM(IntEnum):
    NOSE = 0
    LEFT_EAR = 7
    RIGHT_EAR = 8
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28


def to_metric(landmarks: np.ndarray, width: int, height: int, frame_margin: float = 0.02) -> np.ndarray:
    """(33,4) normalised image landmarks -> frame-height units (aspect-ratio corrected).

    Landmarks that MediaPipe extrapolated OUTSIDE the image (e.g. hips below a desk webcam's frame)
    get visibility 0: their coordinates are guesses, not measurements.
    """
    out = landmarks.astype(np.float32, copy=True)
    inside = ((out[:, 0] >= -frame_margin) & (out[:, 0] <= 1 + frame_margin)
              & (out[:, 1] >= -frame_margin) & (out[:, 1] <= 1 + frame_margin))
    out[~inside, 3] = 0.0
    out[:, 0] *= width / float(height)
    return out


def angle_deg(a, b, c) -> float:
    """Interior angle at point b (degrees) formed by a-b-c."""
    ba = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    bc = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-9:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))))


def angle_from_vertical(vec) -> float:
    """Angle (0-180) between a vector and straight UP in image coordinates (y down)."""
    return float(np.degrees(np.arctan2(abs(vec[0]), -vec[1])))


def angle_from_down(vec) -> float:
    """Angle (0-180) between a vector and straight DOWN in image coordinates (y down)."""
    return float(np.degrees(np.arctan2(abs(vec[0]), vec[1])))


@dataclass
class NormalizedPose:
    xy: np.ndarray            # (33,2) torso-normalised coordinates (origin = hip centre, unit = torso length)
    vis: np.ndarray           # (33,) visibility
    torso_length: float       # in metric (frame-height) units
    hip_center: np.ndarray    # metric units (virtual point in "upper" mode)
    shoulder_center: np.ndarray   # normalised units
    shoulder_width: float     # normalised units (shoulder width / torso length)
    min_vis: float
    mode: str = "full"        # "full": real shoulders+hips | "upper": hips not visible, torso length estimated
    both_shoulders: bool = True

    def has(self, *indices) -> bool:
        return all(self.vis[int(i)] >= self.min_vis for i in indices)

    def joint_angle(self, a, b, c) -> float:
        return angle_deg(self.xy[int(a)], self.xy[int(b)], self.xy[int(c)])


def normalize(landmarks_metric: np.ndarray, min_visibility: float = 0.5,
              ref_torso_ratio: float = 1.3) -> Optional[NormalizedPose]:
    """Normalise a pose; None when there is not enough reliable torso information.

    full  mode: at least one shoulder AND one hip visible.  A single visible side is paired
                (same-side shoulder + hip), which keeps side views usable.
    upper mode: both shoulders visible but no hip (typical desk webcam).  The torso length is
                ESTIMATED as ref_torso_ratio x shoulder width and the hip centre is placed
                straight below the shoulders, so tilt-from-vertical is unknown in this mode.
    """
    vis = landmarks_metric[:, 3]
    xy = landmarks_metric[:, :2].astype(np.float64)
    shoulders = [int(i) for i in (LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER) if vis[int(i)] >= min_visibility]
    hips = [int(i) for i in (LM.LEFT_HIP, LM.RIGHT_HIP) if vis[int(i)] >= min_visibility]
    if not shoulders:
        return None
    width_raw = float(np.linalg.norm(xy[LM.LEFT_SHOULDER] - xy[LM.RIGHT_SHOULDER]))

    if hips:
        if len(shoulders) == 1 or len(hips) == 1:          # pair the same side when one side is hidden
            for s_i, h_i in ((LM.LEFT_SHOULDER, LM.LEFT_HIP), (LM.RIGHT_SHOULDER, LM.RIGHT_HIP)):
                if int(s_i) in shoulders and int(h_i) in hips:
                    shoulders, hips = [int(s_i)], [int(h_i)]
                    break
        sh_c, hip_c = xy[shoulders].mean(axis=0), xy[hips].mean(axis=0)
        torso = float(np.linalg.norm(sh_c - hip_c))
        mode = "full"
    elif len(shoulders) == 2 and width_raw > 1e-3:
        sh_c = xy[shoulders].mean(axis=0)
        torso = ref_torso_ratio * width_raw
        hip_c = sh_c + np.array([0.0, torso])
        mode = "upper"
    else:
        return None
    if torso < 1e-3:
        return None
    norm_xy = (xy - hip_c) / torso
    return NormalizedPose(
        xy=norm_xy, vis=vis.astype(np.float64), torso_length=torso, hip_center=hip_c,
        shoulder_center=(sh_c - hip_c) / torso, shoulder_width=width_raw / torso,
        min_vis=min_visibility, mode=mode, both_shoulders=len(shoulders) == 2 or mode == "upper")
