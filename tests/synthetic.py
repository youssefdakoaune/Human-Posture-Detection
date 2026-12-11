"""Synthetic skeleton generator for unit tests (no camera needed).

Builds (33,4) landmark arrays in frame-height ("metric") units.  A person is described in
torso-length units and then scaled/translated, so tests can reproduce standing, sitting,
bending, squatting, arms raised, walking and falling without any video.
"""
import math
import numpy as np

ASPECT = 640 / 480
LEG_POSES = {"stand": (0, 180), "sit": (90, 90), "squat": (65, 55)}   # thigh angle from down, knee angle


def _dir(psi_deg):
    r = math.radians(psi_deg)
    return np.array([math.sin(r), math.cos(r)])


def make_pose(cx=0.5, cy=0.55, scale=0.18, incline=0.0, legs="stand", arms="down", head=1.0,
              tilt=0.0, ankle_shift=(0, 0, 0, 0), vis=0.95, hidden_vis=0.05,
              view="front", front_lean=0.0, head_fwd=None, hips_visible=True):
    """view="front": shoulders ~0.77 torso lengths apart.  view="side": shoulders overlap, `incline`
    is the real forward tilt, `head_fwd` = ear-over-shoulder angle.  front_lean: trunk leaning toward
    the camera (torso foreshortened by cos(front_lean)).  hips_visible=False: desk webcam."""
    xy, v = {}, np.full(33, vis)
    up = np.array([math.sin(math.radians(incline)), -math.cos(math.radians(incline))])
    shc = up * math.cos(math.radians(front_lean))
    half_sh, half_hip = (0.385, 0.25) if view == "front" else (0.05, 0.03)
    off = np.array([math.cos(math.radians(tilt)), math.sin(math.radians(tilt))]) * half_sh
    xy[11], xy[12] = shc - off, shc + off
    xy[23], xy[24] = np.array([-half_hip, 0.0]), np.array([half_hip, 0.0])
    if view == "side" and head_fwd is not None:
        phi = math.radians(head_fwd)
        ear = shc + 0.5 * np.array([math.sin(phi), -math.cos(phi)])
        xy[7], xy[8] = ear, ear + [0.02, 0.0]
        nose = ear + [0.12, 0.04]
        xy[0] = nose
    else:
        nose = shc + up * 0.42 * head
        xy[0], xy[7], xy[8] = nose, nose + [-0.15, 0.05], nose + [0.15, 0.05]
    for sh, el, wr, sg in ((11, 13, 15, -1), (12, 14, 16, 1)):
        s = xy[sh]
        if arms == "up":
            xy[el], xy[wr] = s + [sg * 0.1, -0.5], s + [sg * 0.1, -1.0]
        else:
            xy[el], xy[wr] = s + [sg * 0.03, 0.5], s + [sg * 0.03, 1.0]
    if legs == "hidden":
        for hip, knee, ankle in ((23, 25, 27), (24, 26, 28)):
            xy[knee], xy[ankle] = xy[hip] + [0, 0.9], xy[hip] + [0, 1.8]
            v[knee] = v[ankle] = hidden_vis
    else:
        phi, theta = LEG_POSES[legs]
        for hip, knee, ankle in ((23, 25, 27), (24, 26, 28)):
            xy[knee] = xy[hip] + 0.9 * _dir(phi)
            xy[ankle] = xy[knee] + 0.9 * _dir(phi - (180 - theta))
    xy[27] = xy[27] + [ankle_shift[0], ankle_shift[1]]
    xy[28] = xy[28] + [ankle_shift[2], ankle_shift[3]]
    for i in (1, 2, 3, 4, 5, 6, 9, 10):
        xy[i] = xy[0]
    for i, src in ((17, 15), (19, 15), (21, 15), (18, 16), (20, 16), (22, 16),
                   (29, 27), (31, 27), (30, 28), (32, 28)):
        xy[i] = xy[src]
        v[i] = v[src]
    if not hips_visible:
        v[23] = v[24] = hidden_vis
    out = np.zeros((33, 4), dtype=np.float32)
    for i in range(33):
        out[i, :2] = np.array([cx, cy]) + scale * np.asarray(xy[i])
        out[i, 3] = v[i]
    return out


def walking_shift(t, freq=1.0, amp=0.5):
    s = math.sin(2 * math.pi * freq * t)
    return (amp * s, 0.1 * max(0, s), -amp * s, 0.1 * max(0, -s))


def to_image_norm(metric):
    """Metric landmarks -> normalised image coordinates (what detectors return)."""
    out = metric.copy()
    out[:, 0] /= ASPECT
    return out


# landmark index pairs swapped by a mirror image (left <-> right)
_SWAP = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
         (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


def mirror_pose(lm, axis_x=1.0):
    """What a horizontally flipped camera would deliver: x -> axis_x - x AND left/right labels swapped."""
    out = lm.copy()
    out[:, 0] = axis_x - out[:, 0]
    for a, b in _SWAP:
        out[[a, b]] = out[[b, a]]
    return out
