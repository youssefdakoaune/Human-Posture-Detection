"""Central, user-tunable configuration.

Every threshold used by the classifier / abnormal detector lives here so it can be tuned
without touching algorithm code.  A JSON file (`data/thresholds.json`) can override any
value, e.g. {"abnormal": {"prolonged_sitting_s": 2700}}.
"""
import json
from dataclasses import dataclass, field, asdict, fields, replace
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
DB_PATH = DATA_DIR / "pose_events.db"
THRESHOLDS_PATH = DATA_DIR / "thresholds.json"
MODEL_PATH = DATA_DIR / "pose_landmarker_lite.task"   # downloaded on first multi-person run


@dataclass
class DetectorConfig:
    camera_index: int = 0
    frame_width: int = 640            # frames are downscaled to this width for speed
    model_complexity: int = 1         # 0 fast / 1 balanced / 2 accurate (single-person Pose)
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    smooth_landmarks: bool = True
    max_people: int = 4               # multi-person: maximum skeletons per frame
    hog_interval: int = 5             # multi-person HOG fallback: re-scan every N frames
    mirror_webcam: bool = True        # show the webcam like a mirror (analysis stays un-mirrored)
    use_frame_grabber: bool = True    # webcam: capture in a separate thread, always analyse newest frame
    camera_fourcc: str = "MJPG"       # MJPG lowers USB bandwidth/latency on Windows webcams ("" = default)
    model_download_timeout_s: float = 8.0


@dataclass
class ClassifierThresholds:
    """See docs/POSTURE_MATH.md for the meaning/derivation of every value below."""
    min_visibility: float = 0.5           # landmark counts as "seen" above this (and must be inside the frame)
    hold_unknown_s: float = 1.0           # keep the last posture this long when landmarks briefly vanish

    # --- arms / legs / walking (unchanged from the first version)
    arms_raise_margin: float = 0.15       # wrist above shoulder by this many torso lengths
    require_both_arms: bool = True
    squat_knee_max_deg: float = 85.0      # deep knee flexion (parallel squat ~90 is ambiguous with sitting)
    squat_hip_ankle_max: float = 1.0      # hip-to-ankle drop (torso lengths) in a squat
    sit_knee_max_deg: float = 150.0       # both knees bent
    sit_hip_ankle_max: float = 1.6        # hips close to ankle height
    thigh_drop_sit_max: float = 0.6       # knees visible, ankles hidden: knee below hip by < this => sitting
    assume_sitting_if_legs_hidden: bool = True   # desk webcam: legs not visible => sitting
    walk_window_s: float = 2.0
    walk_min_span_s: float = 1.0
    walk_amplitude: float = 0.25          # ankle swing (torso lengths) needed
    walk_deadband: float = 0.06
    walk_min_crossings: int = 2           # leg swaps within the window
    smooth_window: int = 7                # majority vote over the last N frames

    # --- trunk tilt bands (ISO 11226 style): <20 upright | 20-40 slight lean | 40-60 forward bending | >=60 extreme
    trunk_ok_deg: float = 20.0
    bend_angle_deg: float = 40.0          # estimated torso tilt => "Forward bending"
    extreme_bend_deg: float = 60.0        # estimated torso tilt => "Extreme Back Bending"

    # --- lying down
    lying_torso_deg: float = 65.0
    lying_leg_deg: float = 60.0           # hip->ankle direction away from vertical
    lying_aspect: float = 1.4             # body bounding box width/height when legs are hidden

    # --- anthropometric references (replaced per person by calibration)
    ref_torso_ratio: float = 1.30         # torso length / shoulder width, upright, facing camera
    ref_head_ratio: float = 0.55          # nose-to-shoulder-line height / shoulder width, upright

    # --- view estimation from shoulder width / torso length (front ~0.77, side ~0.1-0.35)
    view_front_ratio: float = 0.75
    view_side_ratio: float = 0.35

    # --- slouch evidence fusion: each cue ramps 0 (fine) -> 1 (bad) between its ok/bad limits
    slouch_trunk_bad_deg: float = 50.0    # trunk / foreshortening tilt where the cue reaches 1
    slouch_head_ok: float = 0.85          # head ratio relative to reference: >= ok -> 0
    slouch_head_bad: float = 0.45         #                                   <= bad -> 1
    slouch_ear_ok_deg: float = 30.0       # ear-over-shoulder angle (craniovertebral angle 60 deg)
    slouch_ear_bad_deg: float = 55.0      # (craniovertebral angle 35 deg)
    w_trunk: float = 0.35
    w_foreshortening: float = 0.30
    w_head_drop: float = 0.35
    w_forward_head: float = 0.30
    slouch_score_extreme: float = 0.60
    slouch_score_slight: float = 0.35
    slouch_min_agree: int = 2             # at least this many cues must be >= 0.5
    slouch_single_cue_min: float = 0.85   # if only ONE cue is measurable it must be this strong
    calibration_seconds: float = 3.0


@dataclass
class AbnormalThresholds:
    prolonged_sitting_s: float = 1800.0   # 30 min
    sitting_break_s: float = 120.0        # non-sitting this long resets the sitting timer
    bad_sit_lean_deg: float = 25.0
    bad_sit_shoulder_tilt_deg: float = 12.0
    bad_sit_head_drop_ratio: float = 0.30  # nose-to-shoulder height / shoulder width (front view)
    bad_sit_onset_s: float = 5.0
    bad_sit_release_s: float = 3.0
    excessive_bend_onset_s: float = 3.0
    excessive_bend_release_s: float = 1.5
    fall_drop_speed: float = 1.5          # hip descent, torso-lengths per second
    fall_lookback_s: float = 0.6
    fall_min_drop: float = 0.6            # net hip descent (torso lengths) to count as a fall
    fall_confirm_window_s: float = 3.0
    fall_horizontal_deg: float = 60.0     # torso tilt from vertical considered "lying"
    fall_horizontal_aspect: float = 1.3   # body bbox width/height considered "lying"
    fall_still_s: float = 1.0
    fall_still_speed: float = 0.8
    fall_clear_s: float = 2.0
    sudden_speed: float = 4.0             # body-centre speed, torso-lengths per second
    sudden_onset_s: float = 0.1
    sudden_release_s: float = 1.0
    sudden_cooldown_s: float = 5.0


@dataclass
class TrackerConfig:
    max_age_s: float = 1.5     # forget a person unseen for this long
    min_hits: int = 2          # detections needed before a track is reported
    gate: float = 1.2          # max centre distance (in body-sizes) for a match
    duplicate_iou: float = 0.7


@dataclass
class AppConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    classifier: ClassifierThresholds = field(default_factory=ClassifierThresholds)
    abnormal: AbnormalThresholds = field(default_factory=AbnormalThresholds)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "AppConfig":
        """Defaults, overridden by the JSON file if it exists. Unknown keys are ignored."""
        cfg = cls()
        path = Path(path or THRESHOLDS_PATH)
        if path.exists():
            try:
                overrides = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as err:
                print(f"[WARN] Could not read {path}: {err}. Using defaults.")
                return cfg
            for section in fields(cls):
                values = overrides.get(section.name, {})
                valid = {f.name for f in fields(getattr(cfg, section.name))}
                setattr(cfg, section.name,
                        replace(getattr(cfg, section.name), **{k: v for k, v in values.items() if k in valid}))
        return cfg

    @classmethod
    def demo(cls) -> "AppConfig":
        """Short timers so every alert can be demonstrated in seconds."""
        cfg = cls.load()
        cfg.abnormal = replace(cfg.abnormal, prolonged_sitting_s=20.0, sitting_break_s=5.0,
                               bad_sit_onset_s=2.0, excessive_bend_onset_s=1.5)
        return cfg

    def save(self, path: Optional[Path] = None) -> None:
        path = Path(path or THRESHOLDS_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
