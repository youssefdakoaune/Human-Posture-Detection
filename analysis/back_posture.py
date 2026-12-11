"""Back-posture (slouch) evidence fusion.  Maths and references: docs/POSTURE_MATH.md.

No single angle decides.  Up to four independent geometric CUES are measured; each is mapped to
[0,1] with a linear ramp between an "acceptable" and a "bad" limit, weighted by how reliable it
is for the current camera view, and fused:

    score = sum(w_i * c_i) / sum(w_i)          (only cues that can be measured are used)

"Extreme" additionally requires AGREEMENT: at least `slouch_min_agree` cues >= 0.5 (or a single
very strong cue when only one is measurable).  This is what keeps normal sitting from being
labelled as abnormal back bending.
"""
import math
from dataclasses import dataclass, field
from typing import Dict, Optional

from config import ClassifierThresholds


def ramp(x: float, ok: float, bad: float) -> Optional[float]:
    """0 at `ok`, 1 at `bad`, linear in between, clipped.  Works for ok<bad and ok>bad.  NaN -> None."""
    if x is None or x != x:
        return None
    return min(1.0, max(0.0, (x - ok) / (bad - ok)))


def view_factor(width_ratio: float, thr: ClassifierThresholds) -> float:
    """1 = side view, 0 = front view, from shoulder width / torso length (NaN -> side: one shoulder hidden)."""
    if width_ratio is None or width_ratio != width_ratio:
        return 1.0
    return min(1.0, max(0.0, (thr.view_front_ratio - width_ratio) / (thr.view_front_ratio - thr.view_side_ratio)))


@dataclass
class SlouchResult:
    score: float = 0.0
    extreme: bool = False
    slight: bool = False
    n_cues: int = 0
    cues: Dict[str, float] = field(default_factory=dict)
    view: float = 0.0


def evaluate_slouch(f: Dict[str, float], thr: ClassifierThresholds, ref_head_ratio: float) -> SlouchResult:
    """Fuse the cues found in feature dict `f` (see PostureClassifier._features)."""
    v = view_factor(f.get("shoulder_width", float("nan")), thr)
    head_rel = f["head_ratio"] / ref_head_ratio if f["head_ratio"] == f["head_ratio"] else float("nan")
    candidates = (
        # name,            cue value,                                             weight
        ("trunk",          ramp(f["inclination"], thr.trunk_ok_deg, thr.slouch_trunk_bad_deg),   thr.w_trunk * v),
        ("foreshortening", ramp(f["tilt_front"], thr.trunk_ok_deg, thr.slouch_trunk_bad_deg),    thr.w_foreshortening * (1 - v)),
        ("head_drop",      ramp(head_rel, thr.slouch_head_ok, thr.slouch_head_bad),              thr.w_head_drop * (1 - v)),
        ("forward_head",   ramp(f["ear_angle"], thr.slouch_ear_ok_deg, thr.slouch_ear_bad_deg),  thr.w_forward_head * v),
    )
    cues, wsum, acc = {}, 0.0, 0.0
    for name, value, weight in candidates:
        if value is not None and weight > 1e-6:
            cues[name] = value
            wsum += weight
            acc += weight * value
    if wsum <= 0:
        return SlouchResult(view=v)
    score = acc / wsum
    agree = sum(1 for c in cues.values() if c >= 0.5)
    if len(cues) == 1:
        extreme = score >= thr.slouch_single_cue_min
    else:
        extreme = score >= thr.slouch_score_extreme and agree >= thr.slouch_min_agree
    return SlouchResult(score=score, extreme=extreme, slight=(not extreme and score >= thr.slouch_score_slight),
                        n_cues=len(cues), cues=cues, view=v)
