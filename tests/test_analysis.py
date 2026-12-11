"""Stages 2-4: geometry, posture classification and abnormal detection on synthetic poses."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from analysis.abnormal_detector import AbnormalDetector, AlertType
from analysis.geometry import angle_deg, normalize
from analysis.posture_classifier import Posture, PostureClassifier
from config import AbnormalThresholds, ClassifierThresholds
from tests.synthetic import make_pose, walking_shift

FPS = 30.0


def classify(frames_fn, seconds=2.0, thr=None):
    clf, res = PostureClassifier(thr or ClassifierThresholds()), None
    for i in range(int(seconds * FPS)):
        res = clf.update(frames_fn(i / FPS), i / FPS)
    return res


# ---------------------------------------------------------------- geometry
def test_angle_and_normalisation_invariance():
    assert abs(angle_deg((1, 0), (0, 0), (0, 1)) - 90) < 1e-6
    a = normalize(make_pose(cx=0.3, cy=0.5, scale=0.15))
    b = normalize(make_pose(cx=0.7, cy=0.6, scale=0.25))
    assert np.allclose(a.xy, b.xy, atol=1e-4), "normalised pose must ignore position and size"


def test_missing_core_landmarks():
    lm = make_pose()
    lm[23, 3] = 0.1                       # one hip hidden: the visible side is used
    assert normalize(lm) is not None and normalize(lm).mode == "full"
    lm[24, 3] = 0.1                       # both hips hidden: upper-body mode (torso length estimated)
    assert normalize(lm).mode == "upper"
    lm[[11, 12], 3] = 0.1                 # shoulders hidden too: nothing to normalise
    assert normalize(lm) is None


# ------------------------------------------------------------ classification
def test_standing():
    assert classify(lambda t: make_pose(legs="stand")).posture == Posture.STANDING

def test_sitting_legs_visible():
    assert classify(lambda t: make_pose(legs="sit")).posture == Posture.SITTING

def test_sitting_legs_hidden_desk_camera():
    assert classify(lambda t: make_pose(legs="hidden")).posture == Posture.SITTING

def test_forward_bending():
    assert classify(lambda t: make_pose(incline=50)).posture == Posture.FORWARD_BENDING

def test_squatting():
    assert classify(lambda t: make_pose(legs="squat")).posture == Posture.SQUATTING

def test_raising_arms():
    assert classify(lambda t: make_pose(arms="up")).posture == Posture.RAISING_ARMS

def test_walking_needs_temporal_motion():
    walking = classify(lambda t: make_pose(ankle_shift=walking_shift(t)), seconds=3)
    assert walking.posture == Posture.WALKING
    assert classify(lambda t: make_pose(), seconds=3).posture == Posture.STANDING

def test_low_visibility_is_unknown():
    lm = make_pose(); lm[:, 3] = 0.1
    assert classify(lambda t: lm).posture == Posture.UNKNOWN

def test_thresholds_are_configurable():
    assert classify(lambda t: make_pose(incline=62)).posture == Posture.EXTREME_BACK_BENDING
    relaxed = ClassifierThresholds(bend_angle_deg=80.0, extreme_bend_deg=85.0)
    assert classify(lambda t: make_pose(incline=62), thr=relaxed).posture == Posture.STANDING


# ------------------------------------------------------------------ alerts
def run(person_fn, seconds, thr, det=None, clf=None, t0=0.0, fps=FPS):
    det = det or AbnormalDetector(1, thr)
    clf = clf or PostureClassifier()
    events = []
    for i in range(int(seconds * fps)):
        t = t0 + i / fps
        lm = person_fn(t - t0)
        events += det.update(clf.update(lm, t), lm, t)
    return det, clf, events

def starts(events, atype):
    return [e for e in events if e.alert_type == atype and e.kind == "start"]

def test_prolonged_sitting_single_alert_then_end():
    thr = AbnormalThresholds(prolonged_sitting_s=10, sitting_break_s=5)
    det, clf, ev = run(lambda t: make_pose(legs="hidden"), 40, thr)
    assert len(starts(ev, AlertType.PROLONGED_SITTING)) == 1, "no duplicate alerts"
    _, _, ev2 = run(lambda t: make_pose(), 7, thr, det=det, clf=clf, t0=40)
    ends = [e for e in ev2 if e.alert_type == AlertType.PROLONGED_SITTING and e.kind == "end"]
    assert len(ends) == 1 and ends[0].duration_s > 20

def test_short_sitting_no_alert():
    thr = AbnormalThresholds(prolonged_sitting_s=10)
    assert not run(lambda t: make_pose(legs="hidden"), 6, thr)[2]

def test_incorrect_sitting_needs_duration():
    thr = AbnormalThresholds(bad_sit_onset_s=5)
    lean = lambda t: make_pose(legs="hidden", incline=32)     # leaning but below bend threshold
    assert not starts(run(lean, 3, thr)[2], AlertType.INCORRECT_SITTING)
    assert len(starts(run(lean, 7, thr)[2], AlertType.INCORRECT_SITTING)) == 1

def test_good_sitting_no_alert():
    assert not run(lambda t: make_pose(legs="hidden"), 20, AbnormalThresholds())[2]

def test_excessive_bending():
    ev = run(lambda t: make_pose(incline=75), 5, AbnormalThresholds())[2]
    assert len(starts(ev, AlertType.EXCESSIVE_BENDING)) == 1

def test_momentary_bend_ignored():
    thr = AbnormalThresholds()
    det, clf, ev = run(lambda t: make_pose(incline=75), 1.0, thr)
    _, _, ev2 = run(lambda t: make_pose(), 5, thr, det=det, clf=clf, t0=1.0)
    assert not starts(ev + ev2, AlertType.EXCESSIVE_BENDING)

def fall_person(t):
    if t < 2.0:
        return make_pose(cy=0.5)
    k = min(1.0, (t - 2.0) / 0.4)                 # 0.4 s fall
    return make_pose(cx=0.5 + 0.1 * k, cy=0.5 + 0.38 * k, incline=88 * k, legs="stand")

def test_fall_detected_once():
    ev = run(fall_person, 7, AbnormalThresholds())[2]
    assert len(starts(ev, AlertType.POTENTIAL_FALL)) == 1

def test_quick_sit_is_not_a_fall():
    def person(t):
        k = min(1.0, max(0.0, (t - 2.0) / 0.4))
        return make_pose(cy=0.5 + 0.2 * k, legs="sit" if k > 0.5 else "stand")
    assert not starts(run(person, 7, AbnormalThresholds())[2], AlertType.POTENTIAL_FALL)

def test_quick_bend_is_not_a_fall():
    def person(t):
        k = min(1.0, max(0.0, (t - 2.0) / 0.4))
        return make_pose(incline=75 * k)           # hips do not drop
    assert not starts(run(person, 7, AbnormalThresholds())[2], AlertType.POTENTIAL_FALL)

def test_sudden_movement():
    def person(t):                                 # lurches 0.08 per frame (~13 torso-lengths/s) for 0.2 s
        frames_moving = min(6, max(0, int((t - 1.0) * FPS)))
        return make_pose(cx=0.3 + 0.08 * frames_moving)
    ev = run(person, 4, AbnormalThresholds())[2]
    assert len(starts(ev, AlertType.SUDDEN_MOVEMENT)) == 1

def test_normal_walking_no_alerts():
    ev = run(lambda t: make_pose(cx=0.2 + 0.15 * t, ankle_shift=walking_shift(t)), 4, AbnormalThresholds())[2]
    assert not ev


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("PASS", name)
            except AssertionError as err:
                failed += 1; print("FAIL", name, err)
    sys.exit(1 if failed else 0)
