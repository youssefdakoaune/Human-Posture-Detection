"""Glue layer: detection -> tracking -> classification -> abnormal detection -> logging -> drawing.

The GUI and the command-line evaluation tool both use `AnalysisPipeline.process_frame`; no GUI
code lives here, so the whole analysis can be tested headlessly.
"""
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np

from analysis.abnormal_detector import AbnormalDetector, AlertEvent
from analysis.geometry import to_metric
from analysis.posture_classifier import Posture, PostureClassifier
from config import AppConfig
from database.database_manager import DatabaseManager
from detection.drawing import draw_overlay, draw_person
from detection.factory import create_detector
from detection.person_tracker import PersonTracker
from utils.helpers import FPSCounter


SEGMENT_FLUSH_S = 30.0   # long postures are stored in chunks of this length


@dataclass
class PersonView:
    track_id: int
    posture: str
    confidence: float
    alerts: List[str]


@dataclass
class FrameResult:
    frame: np.ndarray                      # annotated BGR frame
    persons: List[PersonView]
    new_events: List[AlertEvent]
    fps: float
    status: str
    posture_seconds: Dict[str, float]
    alert_total: int
    t: float
    detect_ms: float = 0.0
    analysis_ms: float = 0.0
    notice: str = ""                       # e.g. calibration progress


@dataclass
class _PersonState:
    classifier: PostureClassifier
    abnormal: AbnormalDetector
    posture: Optional[Posture] = None
    posture_since: float = 0.0
    alert_rows: Dict[str, int] = field(default_factory=dict)


class AnalysisPipeline:
    def __init__(self, cfg: Optional[AppConfig] = None, db: Optional[DatabaseManager] = None,
                 multi_person: bool = False, source_label: str = "unknown", detector=None,
                 mirror: bool = False):
        self.cfg, self.db = cfg or AppConfig.load(), db
        self.mirror = mirror                   # DISPLAY only: analysis always uses the un-mirrored frame
        self._calib_request = None
        self._calib_until = 0.0
        self.detector = detector or create_detector(multi_person, self.cfg.detector)
        self.backend_name = getattr(self.detector, "name", type(self.detector).__name__)
        self.tracker = PersonTracker(self.cfg.tracker)
        self.fps = FPSCounter()
        self._states: Dict[int, _PersonState] = {}
        self._t0: Optional[float] = None
        self._wall0 = time.time()
        self._last_t: Optional[float] = None
        self.posture_seconds: Dict[str, float] = defaultdict(float)
        self.alert_total = 0
        self.session_id = db.start_session(source_label, "multi" if multi_person else "single") if db else None

    # ---------------------------------------------------------------- main API
    def process_frame(self, frame_bgr: np.ndarray, t: float) -> FrameResult:
        """Analyse one frame. `t` is analysis time in seconds (monotonic; video time for files)."""
        if self._t0 is None:
            self._t0 = t
        h, w = frame_bgr.shape[:2]
        t_start = time.perf_counter()
        detections = self.detector.detect(frame_bgr, int(t * 1000))
        detect_ms = (time.perf_counter() - t_start) * 1000.0
        tracks, removed = self.tracker.update(detections, t)
        if self._calib_request is not None:     # start per-person calibration of upright references
            duration, self._calib_request = self._calib_request, None
            self._calib_until = t + duration
            for st in self._states.values():
                st.classifier.begin_calibration(t, duration)

        events: List[AlertEvent] = []
        for tid in removed:                                  # person left the scene
            events += self._finalize(tid, t)

        dt = 0.0 if self._last_t is None else min(max(t - self._last_t, 0.0), 0.5)
        self._last_t = t
        views: List[PersonView] = []
        pending_draw = []
        for tr in tracks:
            st = self._states.get(tr.track_id)
            if st is None:       # state is bound to the track ID: alerts can never leak to another person
                st = self._states[tr.track_id] = _PersonState(
                    PostureClassifier(self.cfg.classifier), AbnormalDetector(tr.track_id, self.cfg.abnormal))
                if t < self._calib_until:       # person appeared during calibration
                    st.classifier.begin_calibration(t, self._calib_until - t)
            metric = to_metric(tr.landmarks, w, h)
            res = st.classifier.update(metric, t)
            new = st.abnormal.update(res, metric, t)
            for ev in new:
                self._log_alert(st, ev)
            events += new
            self._track_segment(tr.track_id, st, res.posture, t)
            if res.posture != Posture.UNKNOWN:
                self.posture_seconds[res.posture.value] += dt
            alerts = [k.value for k in st.abnormal.active_alerts]
            views.append(PersonView(tr.track_id, res.posture.value, res.confidence, alerts))
            pending_draw.append((tr, res, bool(alerts)))

        self.alert_total += sum(1 for e in events if e.kind == "start")
        fps = self.fps.tick()
        status = f"Detected: {len(views)} person(s)" if views else "No person detected"
        analysis_ms = (time.perf_counter() - t_start) * 1000.0 - detect_ms
        # Mirror view: flip the picture and the landmark x-coordinates for DRAWING only, then write the text
        # afterwards so it stays readable.  All classification above used the original, un-mirrored data.
        out = cv2.flip(frame_bgr, 1) if self.mirror else frame_bgr.copy()
        for tr, res, alerting in pending_draw:
            lm = tr.landmarks
            if self.mirror:
                lm = lm.copy()
                lm[:, 0] = 1.0 - lm[:, 0]
            draw_person(out, lm, tr.track_id, [f"ID {tr.track_id}: {res.posture.value}"], alerting,
                        self.cfg.classifier.min_visibility)
        notice = "Calibrating: hold an upright, natural posture..." if t < self._calib_until else ""
        draw_overlay(out, status, fps, [f"ID {v.track_id} {a}" for v in views for a in v.alerts],
                     detail=f"{detect_ms:.0f} ms", notice=notice)
        return FrameResult(out, views, events, fps, status, dict(self.posture_seconds), self.alert_total, t,
                           detect_ms, analysis_ms, notice)

    def calibrate(self, duration_s=None) -> None:
        """Measure every visible person's upright reference posture over the next few seconds."""
        self._calib_request = duration_s or self.cfg.classifier.calibration_seconds

    def close(self) -> None:
        end_t = self._last_t if self._last_t is not None else 0.0
        for tid in list(self._states):
            self._finalize(tid, end_t)
        if self.db and self.session_id is not None:
            self.db.end_session(self.session_id)
        if hasattr(self.detector, "close"):
            self.detector.close()

    # ---------------------------------------------------------------- internals
    def _wall(self, t: float) -> float:
        return self._wall0 + (t - (self._t0 or 0.0))

    def _log_alert(self, st: _PersonState, ev: AlertEvent) -> None:
        if not self.db:
            return
        key = ev.alert_type.value
        if ev.kind == "start":
            st.alert_rows[key] = self.db.log_alert(self.session_id, ev.person_id, key, ev.severity,
                                                   ev.description, self._wall(ev.t))
        elif key in st.alert_rows:
            self.db.finish_alert(st.alert_rows.pop(key), ev.duration_s)

    def _track_segment(self, tid: int, st: _PersonState, posture: Posture, t: float) -> None:
        if posture == st.posture:
            if t - st.posture_since >= SEGMENT_FLUSH_S:      # long posture: save progress so the
                self._close_segment(tid, st, t)              # statistics are available while running
                st.posture_since = t
            return
        self._close_segment(tid, st, t)
        st.posture, st.posture_since = posture, t

    def _close_segment(self, tid: int, st: _PersonState, t: float) -> None:
        if self.db and st.posture not in (None, Posture.UNKNOWN) and t - st.posture_since >= 0.3:
            self.db.log_posture_segment(self.session_id, tid, st.posture.value,
                                        self._wall(st.posture_since), self._wall(t))

    def _finalize(self, tid: int, t: float) -> List[AlertEvent]:
        st = self._states.pop(tid, None)
        if st is None:
            return []
        events = st.abnormal.close(t)
        for ev in events:
            self._log_alert(st, ev)
        self._close_segment(tid, st, t)
        return events
