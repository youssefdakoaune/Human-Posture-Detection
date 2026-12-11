"""Stage 4: temporal abnormal-posture / movement detection (one instance per person).

Every alert is "debounced": the condition must hold continuously for `onset` seconds before
the alert starts (ignores brief movements) and must be absent for `release` seconds before it
ends.  An alert therefore produces exactly ONE start event and ONE end event per continuous
episode - no duplicate alerts.

These are experimental, rule-based indications - NOT medical diagnoses.
"""
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from analysis.geometry import LM
from analysis.posture_classifier import Posture, PostureResult
from config import AbnormalThresholds


class AlertType(str, Enum):
    PROLONGED_SITTING = "Prolonged sitting"
    INCORRECT_SITTING = "Incorrect sitting posture"
    EXCESSIVE_BENDING = "Excessive forward bending"
    POTENTIAL_FALL = "Potential fall"
    SUDDEN_MOVEMENT = "Sudden abnormal movement"


SEVERITY = {
    AlertType.PROLONGED_SITTING: "warning",
    AlertType.INCORRECT_SITTING: "warning",
    AlertType.EXCESSIVE_BENDING: "warning",
    AlertType.POTENTIAL_FALL: "critical",
    AlertType.SUDDEN_MOVEMENT: "warning",
}


@dataclass
class AlertEvent:
    person_id: int
    alert_type: AlertType
    kind: str                 # "start" or "end"
    description: str
    severity: str
    t: float                  # analysis time (seconds)
    duration_s: float = 0.0   # only meaningful for "end"


class Debounced:
    """Onset/release/cooldown state machine that turns a noisy boolean into start/end events."""

    def __init__(self, onset: float, release: float, cooldown: float = 0.0):
        self.onset, self.release, self.cooldown = onset, release, cooldown
        self.active = False
        self.started_at = 0.0
        self._true_since: Optional[float] = None
        self._false_since: Optional[float] = None
        self._ended_at = -1e9

    def update(self, condition: bool, t: float) -> Optional[str]:
        if condition:
            self._false_since = None
            if self._true_since is None:
                self._true_since = t
            if (not self.active and t - self._true_since >= self.onset
                    and t - self._ended_at >= self.cooldown):
                self.active, self.started_at = True, t
                return "start"
        else:
            self._true_since = None
            if self.active:
                if self._false_since is None:
                    self._false_since = t
                if t - self._false_since >= self.release:
                    self.active, self._ended_at = False, t
                    return "end"
        return None

    def force_end(self, t: float) -> Optional[str]:
        if self.active:
            self.active, self._ended_at = False, t
            return "end"
        return None


def _fmt(seconds: float) -> str:
    return f"{seconds / 60:.0f} min" if seconds >= 120 else f"{seconds:.0f} s"


class AbnormalDetector:
    def __init__(self, person_id: int, thresholds: Optional[AbnormalThresholds] = None):
        self.person_id = person_id
        self.thr = thresholds or AbnormalThresholds()
        t = self.thr
        self._sit = Debounced(t.prolonged_sitting_s, t.sitting_break_s)
        self._bad_sit = Debounced(t.bad_sit_onset_s, t.bad_sit_release_s)
        self._bend = Debounced(t.excessive_bend_onset_s, t.excessive_bend_release_s)
        self._sudden = Debounced(t.sudden_onset_s, t.sudden_release_s, t.sudden_cooldown_s)
        self._machines: Dict[AlertType, Debounced] = {
            AlertType.PROLONGED_SITTING: self._sit, AlertType.INCORRECT_SITTING: self._bad_sit,
            AlertType.EXCESSIVE_BENDING: self._bend, AlertType.SUDDEN_MOVEMENT: self._sudden}
        self.active_alerts: Dict[AlertType, str] = {}
        self._started: Dict[AlertType, float] = {}
        # motion state
        self._prev: Optional[Tuple[float, np.ndarray, float]] = None   # (t, centre, torso)
        self._speed = 0.0
        self._hip_hist: Deque[Tuple[float, float]] = deque()
        # fall state machine
        self._fall_cand_t: Optional[float] = None
        self._fall_cand_y = 0.0
        self._still_since: Optional[float] = None
        self._fall_active = False
        self._fall_clear_since: Optional[float] = None

    # ------------------------------------------------------------------ public
    def update(self, res: PostureResult, lm_metric: np.ndarray, t: float) -> List[AlertEvent]:
        events: List[AlertEvent] = []
        pose, f = res.pose, res.features
        if pose is None:                         # no reliable data: hold all states
            self._prev = None
            return events
        thr = self.thr
        posture = res.posture

        # 1. prolonged sitting (unknown frames neither extend nor reset the timer)
        if posture != Posture.UNKNOWN:
            # a slouched person in a chair is still sitting: it must not reset the sitting timer
            seated = posture == Posture.SITTING or (posture == Posture.EXTREME_BACK_BENDING and f["sitting_ctx"] > 0)
            self._apply(events, AlertType.PROLONGED_SITTING, self._sit.update(seated, t), t,
                        f"Sitting for more than {_fmt(thr.prolonged_sitting_s)}. Consider standing up and moving.")

        # 2. incorrect sitting posture (only evaluated while sitting)
        reasons: List[str] = []
        if posture == Posture.SITTING:
            if f["inclination"] > thr.bad_sit_lean_deg:
                reasons.append(f"leaning {f['inclination']:.0f} deg")
            if f["shoulder_tilt"] > thr.bad_sit_shoulder_tilt_deg:
                reasons.append(f"uneven shoulders ({f['shoulder_tilt']:.0f} deg)")
            hr = f["head_ratio"]
            if hr == hr and hr < thr.bad_sit_head_drop_ratio:     # hr == hr -> not NaN
                reasons.append("head dropped forward")
            if f.get("slouch_slight", 0) > 0 and not reasons:
                reasons.append(f"rounded back (slouch score {f['slouch_score']:.2f})")
        self._apply(events, AlertType.INCORRECT_SITTING, self._bad_sit.update(bool(reasons), t), t,
                    "Possible incorrect sitting posture: " + ", ".join(reasons))

        # 3. excessive forward bending / extreme slouching = the "Extreme Back Bending" posture
        self._apply(events, AlertType.EXCESSIVE_BENDING,
                    self._bend.update(posture == Posture.EXTREME_BACK_BENDING, t), t,
                    "Extreme back bending / slouching detected. Straighten up if this is unintended.")

        # 4./5. motion based alerts
        speed = self._update_speed(lm_metric, pose, t)
        self._update_fall(events, lm_metric, pose, f, speed, t)
        in_fall_context = self._fall_active or self._fall_cand_t is not None
        self._apply(events, AlertType.SUDDEN_MOVEMENT,
                    self._sudden.update(speed > thr.sudden_speed and not in_fall_context, t), t,
                    "Sudden abnormal body movement detected.")
        return events

    def close(self, t: float) -> List[AlertEvent]:
        """Terminate all open alerts (person lost or session stopped)."""
        events: List[AlertEvent] = []
        for atype, machine in self._machines.items():
            self._apply(events, atype, machine.force_end(t), t, "")
        if self._fall_active:
            self._fall_active = False
            self._apply(events, AlertType.POTENTIAL_FALL, "end", t, "")
        return events

    # ----------------------------------------------------------------- helpers
    def _apply(self, events, atype: AlertType, transition: Optional[str], t: float, description: str):
        if transition == "start":
            self._started[atype] = t
            self.active_alerts[atype] = description
            events.append(AlertEvent(self.person_id, atype, "start", description, SEVERITY[atype], t))
        elif transition == "end" and atype in self.active_alerts:
            desc = self.active_alerts.pop(atype)
            events.append(AlertEvent(self.person_id, atype, "end", desc, SEVERITY[atype], t,
                                     duration_s=t - self._started.get(atype, t)))

    def _update_speed(self, lm: np.ndarray, pose, t: float) -> float:
        """Smoothed body-centre speed in torso lengths per second."""
        centre = (pose.hip_center + (pose.hip_center + pose.shoulder_center * pose.torso_length)) / 2.0
        if self._prev is not None:
            dt = t - self._prev[0]
            if 0 < dt <= 0.5:
                inst = float(np.linalg.norm(centre - self._prev[1]) / (pose.torso_length * dt))
                self._speed = 0.4 * inst + 0.6 * self._speed
            else:
                self._speed = 0.0
        self._prev = (t, centre, pose.torso_length)
        return self._speed

    def _update_fall(self, events, lm, pose, f, speed: float, t: float) -> None:
        """Potential fall = fast hip descent, then body horizontal and still for a moment."""
        thr = self.thr
        hip_y = float(pose.hip_center[1])
        self._hip_hist.append((t, hip_y))
        while self._hip_hist and t - self._hip_hist[0][0] > thr.fall_lookback_s:
            self._hip_hist.popleft()

        visible = lm[lm[:, 3] >= 0.3, :2]
        aspect = 0.0
        if len(visible) >= 4:
            w, h = np.ptp(visible[:, 0]), np.ptp(visible[:, 1])
            aspect = float(w / h) if h > 1e-6 else 99.0
        horizontal = f["inclination"] >= thr.fall_horizontal_deg or aspect >= thr.fall_horizontal_aspect

        if self._fall_active:                    # wait until the person is upright again
            if horizontal:
                self._fall_clear_since = None
            else:
                self._fall_clear_since = self._fall_clear_since if self._fall_clear_since is not None else t
                if t - self._fall_clear_since >= thr.fall_clear_s:
                    self._fall_active = False
                    self._apply(events, AlertType.POTENTIAL_FALL, "end", t, "")
            return

        # candidate: fast downward hip motion within the look-back window
        t0, y0 = self._hip_hist[0]
        if t > t0:
            drop_speed = (hip_y - y0) / (pose.torso_length * (t - t0))
            if drop_speed > thr.fall_drop_speed and self._fall_cand_t is None:
                self._fall_cand_t, self._fall_cand_y, self._still_since = t, y0, None

        if self._fall_cand_t is not None:
            if t - self._fall_cand_t > thr.fall_confirm_window_s:
                self._fall_cand_t = None         # window expired: it was only a quick movement
                return
            net_drop = (hip_y - self._fall_cand_y) / pose.torso_length
            if horizontal and speed < thr.fall_still_speed and net_drop >= thr.fall_min_drop:
                self._still_since = self._still_since if self._still_since is not None else t
                if t - self._still_since >= thr.fall_still_s:
                    self._fall_active, self._fall_cand_t = True, None
                    self._fall_clear_since = None
                    self._apply(events, AlertType.POTENTIAL_FALL, "start", t,
                                "Possible fall detected (fast drop followed by lying position). "
                                "Please check on the person.")
            else:
                self._still_since = None
