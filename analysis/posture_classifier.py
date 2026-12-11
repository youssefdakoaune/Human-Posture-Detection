"""Rule-based posture / action classifier (one instance per tracked person).

Per frame:  normalise -> geometric features -> slouch evidence fusion -> rules -> majority vote.
Rule priority:
  Raising arms > Squatting > Lying down > Extreme Back Bending > Forward bending
  > Sitting > Walking > Standing        (Unknown only when landmarks are insufficient)

Walking needs TEMPORAL information: ankle positions are buffered for ~2 s and walking is
reported when the legs swap sides repeatedly with enough amplitude.
Maths for tilt, foreshortening, head drop and fusion: docs/POSTURE_MATH.md.
"""
from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional

import numpy as np

from analysis.back_posture import SlouchResult, evaluate_slouch, view_factor
from analysis.geometry import LM, NormalizedPose, angle_from_down, angle_from_vertical, normalize
from config import ClassifierThresholds

NAN = float("nan")


class Posture(str, Enum):
    STANDING = "Standing"
    SITTING = "Sitting"
    FORWARD_BENDING = "Forward bending"
    EXTREME_BACK_BENDING = "Extreme Back Bending"
    SQUATTING = "Squatting"
    WALKING = "Walking"
    RAISING_ARMS = "Raising arms"
    LYING = "Lying down"
    UNKNOWN = "Unknown"


@dataclass
class PostureResult:
    posture: Posture                      # stable (smoothed) label
    raw: Posture                          # this frame only
    confidence: float                     # share of recent frames agreeing
    features: Dict[str, float] = field(default_factory=dict)
    pose: Optional[NormalizedPose] = None
    slouch: Optional[SlouchResult] = None


def count_crossings(values, deadband: float) -> int:
    """Sign changes of a signal, ignoring values inside +-deadband (hysteresis)."""
    state, count = 0, 0
    for v in values:
        s = 1 if v > deadband else (-1 if v < -deadband else 0)
        if s != 0:
            if state != 0 and s != state:
                count += 1
            state = s
    return count


class PostureClassifier:
    def __init__(self, thresholds: Optional[ClassifierThresholds] = None):
        self.thr = thresholds or ClassifierThresholds()
        self._votes = deque(maxlen=self.thr.smooth_window)
        self._ankles = deque()            # (t, dx, dy) between left and right ankle
        self._last: Optional[PostureResult] = None
        self._last_t = -1e9
        # per-person references (anthropometric defaults until calibrated)
        self.ref_torso_ratio = self.thr.ref_torso_ratio
        self.ref_head_ratio = self.thr.ref_head_ratio
        self.calibrated = False
        self._calib = None                # dict while calibrating

    # ------------------------------------------------------------ calibration
    def begin_calibration(self, t: float, duration_s: Optional[float] = None) -> None:
        """Measure this person's UPRIGHT reference values for `duration_s` seconds."""
        self._calib = {"until": t + (duration_s or self.thr.calibration_seconds), "h": [], "rho": []}

    @property
    def calibrating(self) -> bool:
        return self._calib is not None

    def _calibration_step(self, f: Dict[str, float], raw: Posture, t: float) -> None:
        c = self._calib
        if c is None:
            return
        front = f["view"] < 0.5
        if front and raw in (Posture.STANDING, Posture.SITTING):
            if f["head_ratio"] == f["head_ratio"]:
                c["h"].append(f["head_ratio"])
            if f["mode_upper"] == 0 and f["shoulder_width"] == f["shoulder_width"]:
                c["rho"].append(1.0 / f["shoulder_width"])
        if t >= c["until"]:
            if len(c["h"]) >= 10:
                self.ref_head_ratio = float(np.clip(np.median(c["h"]), 0.25, 1.2))
                self.calibrated = True
            if len(c["rho"]) >= 10:
                self.ref_torso_ratio = float(np.clip(np.median(c["rho"]), 0.9, 1.9))
            self._calib = None

    # ------------------------------------------------------------------ public
    def update(self, landmarks_metric: np.ndarray, t: float) -> PostureResult:
        pose = normalize(landmarks_metric, self.thr.min_visibility, self.ref_torso_ratio)
        if pose is None:                  # not enough reliable landmarks
            if self._last is not None and t - self._last_t <= self.thr.hold_unknown_s:
                last = self._last         # brief dropout: keep the last posture instead of flickering to Unknown
                return PostureResult(last.posture, Posture.UNKNOWN, last.confidence * 0.5, last.features, None, last.slouch)
            return PostureResult(Posture.UNKNOWN, Posture.UNKNOWN, 0.0)
        feats = self._features(pose, landmarks_metric, t)
        slouch = evaluate_slouch(feats, self.thr, self.ref_head_ratio)
        feats["slouch_score"] = slouch.score
        feats["slouch_slight"] = float(slouch.slight or slouch.extreme)
        raw = self._rule(feats, slouch)
        self._calibration_step(feats, raw, t)
        self._votes.append(raw)
        label, n = Counter(self._votes).most_common(1)[0]
        if list(self._votes).count(raw) == n:   # tie -> prefer the newest evidence
            label = raw
        result = PostureResult(label, raw, n / len(self._votes), feats, pose, slouch)
        self._last, self._last_t = result, t
        return result

    # --------------------------------------------------------------- features
    def _features(self, pose: NormalizedPose, lm_metric: np.ndarray, t: float) -> Dict[str, float]:
        thr, xy = self.thr, pose.xy
        full = pose.mode == "full"
        f: Dict[str, float] = {"mode_upper": float(not full)}

        # -- trunk tilt from vertical (hip centre -> shoulder centre); unknown when hips are only estimated
        f["inclination"] = angle_from_vertical(pose.shoulder_center) if full else NAN
        width = pose.shoulder_width if pose.both_shoulders else NAN
        f["shoulder_width"] = width
        # -- tilt estimated from foreshortening: observed torso length L shrinks to L0*cos(theta)
        #    when the trunk leans toward the camera; L/W (torso/shoulder width) is scale-free.
        if full and width == width and width > 1e-3:
            rho = 1.0 / width
            f["tilt_front"] = float(np.degrees(np.arccos(np.clip(rho / self.ref_torso_ratio, 0.0, 1.0))))
        else:
            f["tilt_front"] = NAN
        tilts = [x for x in (f["inclination"], f["tilt_front"]) if x == x]
        f["tilt_est"] = max(tilts) if tilts else NAN
        f["view"] = float(view_factor(width, thr))

        # -- shoulders / head
        if pose.both_shoulders:
            d = xy[LM.LEFT_SHOULDER] - xy[LM.RIGHT_SHOULDER]
            f["shoulder_tilt"] = float(np.degrees(np.arctan2(abs(d[1]), abs(d[0]) + 1e-9)))
        else:
            f["shoulder_tilt"] = NAN
        f["head_ratio"] = (float((pose.shoulder_center[1] - xy[LM.NOSE][1]) / width)
                           if pose.has(LM.NOSE) and width == width and width > 0.2 else NAN)
        ears = [e for e in (LM.LEFT_EAR, LM.RIGHT_EAR) if pose.has(e)]
        if ears:
            ear = max(ears, key=lambda e: pose.vis[int(e)])
            f["ear_angle"] = angle_from_vertical(xy[ear] - pose.shoulder_center)
        else:
            f["ear_angle"] = NAN

        # -- arms raised: wrist clearly above the same-side shoulder
        up = []
        for wrist, shoulder in ((LM.LEFT_WRIST, LM.LEFT_SHOULDER), (LM.RIGHT_WRIST, LM.RIGHT_SHOULDER)):
            up.append(pose.has(wrist, shoulder) and xy[wrist][1] < xy[shoulder][1] - thr.arms_raise_margin)
        f["arms_up"] = float(all(up) if thr.require_both_arms else any(up))

        # -- legs: knee+ankle visible (full), only knees visible, or hidden
        knee_angles, ankle_drops, thigh_drops, ankle_vecs = [], [], [], []
        for hip, knee, ankle in ((LM.LEFT_HIP, LM.LEFT_KNEE, LM.LEFT_ANKLE),
                                 (LM.RIGHT_HIP, LM.RIGHT_KNEE, LM.RIGHT_ANKLE)):
            if pose.has(hip, knee):
                thigh_drops.append(xy[knee][1] - xy[hip][1])
            if pose.has(hip, knee, ankle):
                knee_angles.append(pose.joint_angle(hip, knee, ankle))
                ankle_drops.append(xy[ankle][1])
                ankle_vecs.append(xy[ankle] - xy[hip])
        legs_full = bool(knee_angles)
        f["legs_visible"] = float(legs_full)
        f["knee_angle"] = max(knee_angles) if legs_full else NAN   # max: walking always has one straighter leg
        f["hip_ankle"] = float(np.mean(ankle_drops)) if legs_full else NAN
        f["thigh_drop"] = float(np.mean(thigh_drops)) if thigh_drops else NAN
        f["leg_incline"] = angle_from_down(np.mean(ankle_vecs, axis=0)) if legs_full else NAN

        vis_pts = lm_metric[lm_metric[:, 3] >= 0.3, :2]
        f["aspect"] = (float(np.ptp(vis_pts[:, 0]) / max(np.ptp(vis_pts[:, 1]), 1e-6)) if len(vis_pts) >= 4 else NAN)

        # -- is the person in a "sitting context"? (used by slouch + sitting rules)
        if legs_full:
            f["sitting_ctx"] = float(f["knee_angle"] < thr.sit_knee_max_deg and f["hip_ankle"] < thr.sit_hip_ankle_max)
        elif thigh_drops:
            f["sitting_ctx"] = float(f["thigh_drop"] < thr.thigh_drop_sit_max)
        else:
            f["sitting_ctx"] = float(thr.assume_sitting_if_legs_hidden)

        # -- walking (temporal): needs both ankles and an upright trunk
        tilt = f["tilt_est"]
        if pose.has(LM.LEFT_ANKLE, LM.RIGHT_ANKLE) and not (tilt == tilt and tilt >= thr.bend_angle_deg):
            dxy = xy[LM.LEFT_ANKLE] - xy[LM.RIGHT_ANKLE]
            self._ankles.append((t, float(dxy[0]), float(dxy[1])))
        while self._ankles and t - self._ankles[0][0] > thr.walk_window_s:
            self._ankles.popleft()
        f["walking"] = float(self._is_walking())
        return f

    def _is_walking(self) -> bool:
        thr = self.thr
        if len(self._ankles) < 6 or self._ankles[-1][0] - self._ankles[0][0] < thr.walk_min_span_s:
            return False
        for column in (1, 2):             # dx (side view) and dy (front view) swing
            vals = [s[column] for s in self._ankles]
            if (max(vals) - min(vals) >= thr.walk_amplitude
                    and count_crossings(vals, thr.walk_deadband) >= thr.walk_min_crossings):
                return True
        return False

    # ------------------------------------------------------------------ rules
    def _rule(self, f: Dict[str, float], slouch: SlouchResult) -> Posture:
        thr = self.thr
        if f["arms_up"]:
            return Posture.RAISING_ARMS
        legs_full = bool(f["legs_visible"])
        if legs_full and f["knee_angle"] < thr.squat_knee_max_deg and f["hip_ankle"] < thr.squat_hip_ankle_max:
            return Posture.SQUATTING
        tilt = f["tilt_est"]
        has_tilt = tilt == tilt
        if has_tilt and tilt >= thr.lying_torso_deg:
            legs_flat = (f["leg_incline"] >= thr.lying_leg_deg) if legs_full else (f["aspect"] == f["aspect"] and f["aspect"] >= thr.lying_aspect)
            if legs_flat:
                return Posture.LYING
        if has_tilt and tilt >= thr.extreme_bend_deg:
            return Posture.EXTREME_BACK_BENDING
        if f["sitting_ctx"] and slouch.extreme:
            return Posture.EXTREME_BACK_BENDING      # slouched back while sitting
        if has_tilt and tilt >= thr.bend_angle_deg:
            return Posture.FORWARD_BENDING
        if legs_full:
            if f["sitting_ctx"]:
                return Posture.SITTING
            return Posture.WALKING if f["walking"] else Posture.STANDING
        if f["thigh_drop"] == f["thigh_drop"]:        # knees visible, ankles hidden
            return Posture.SITTING if f["sitting_ctx"] else Posture.STANDING
        return Posture.SITTING if thr.assume_sitting_if_legs_hidden else Posture.UNKNOWN
