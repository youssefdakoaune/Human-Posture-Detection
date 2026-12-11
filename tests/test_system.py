"""Stages 6-7: tracker, database and end-to-end pipeline with a fake multi-person detector."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from analysis.abnormal_detector import AlertType
from config import AbnormalThresholds, AppConfig
from core.pipeline import AnalysisPipeline
from database.database_manager import DatabaseManager
from detection.person_tracker import PersonTracker
from tests.synthetic import make_pose, to_image_norm

FPS = 30.0


def test_tracker_keeps_ids_when_people_cross():
    tracker, ids = PersonTracker(), {"a": set(), "b": set()}
    for i in range(90):
        t = i / FPS
        k = i / 89
        a = to_image_norm(make_pose(cx=0.2 + 0.6 * k * 1.333, scale=0.12))     # small person moves right
        b = to_image_norm(make_pose(cx=(0.8 - 0.6 * k) * 1.333, scale=0.22))   # large person moves left
        tracks, _ = tracker.update([a, b], t)
        for tr in tracks:
            who = "a" if np.ptp(tr.landmarks[:, 1]) < 0.5 and tr.bbox[3] - tr.bbox[1] < 0.55 else "b"
            ids[who].add(tr.track_id)
    assert len(ids["a"]) == 1 and len(ids["b"]) == 1 and ids["a"] != ids["b"], ids


def test_tracker_drops_and_restarts_lost_person():
    tracker = PersonTracker()
    p = to_image_norm(make_pose())
    for i in range(5):
        tracker.update([p], i / FPS)
    removed = []
    for i in range(5, 80):
        _, r = tracker.update([], i / FPS)
        removed += r
    assert removed == [1]
    tracks, _ = tracker.update([p], 3.0)
    tracks, _ = tracker.update([p], 3.03)
    assert [tr.track_id for tr in tracks] == [2]


def test_database_roundtrip():
    db = DatabaseManager(":memory:")
    sid = db.start_session("test", "single")
    db.log_posture_segment(sid, 1, "Sitting", 100.0, 160.0)
    db.log_posture_segment(sid, 1, "Standing", 160.0, 190.0)
    a = db.log_alert(sid, 1, "Potential fall", "critical", "test", 170.0)
    db.finish_alert(a, 12.5)
    assert db.get_posture_durations(sid) == {"Sitting": 60.0, "Standing": 30.0}
    assert db.get_alert_counts(sid) == {"Potential fall": 1}
    assert db.get_alerts(sid)[0]["duration_s"] == 12.5


class FakeDetector:
    """Returns pre-built skeletons, standing in for a multi-person backend."""
    name = "fake"
    def __init__(self, people_fn): self.people_fn, self.i = people_fn, 0
    def detect(self, frame, ts_ms):
        self.i += 1
        return [to_image_norm(p) for p in self.people_fn(self.i / FPS)]
    def close(self): pass


def test_pipeline_two_people_alerts_not_mixed():
    """Left person sits with a leaning back; right person stands normally. Only the left one may alert."""
    cfg = AppConfig()
    cfg.abnormal = AbnormalThresholds(bad_sit_onset_s=3.0)
    people = lambda t: [make_pose(cx=0.4, legs="hidden", incline=32), make_pose(cx=1.0, legs="stand")]
    db = DatabaseManager(":memory:")
    pipe = AnalysisPipeline(cfg, db, multi_person=True, detector=FakeDetector(people))
    frame = np.zeros((480, 640, 3), np.uint8)
    events = []
    for i in range(int(8 * FPS)):
        res = pipe.process_frame(frame, i / FPS)
        events += res.new_events
    postures = {v.track_id: v.posture for v in res.persons}
    pipe.close()
    assert sorted(postures.values()) == ["Sitting", "Standing"], postures
    bad = [e for e in events if e.alert_type == AlertType.INCORRECT_SITTING and e.kind == "start"]
    assert len(bad) == 1
    sitting_id = [k for k, v in postures.items() if v == "Sitting"][0]
    assert bad[0].person_id == sitting_id and not any(e.person_id != sitting_id for e in events)
    assert db.get_alert_counts(pipe.session_id) == {"Incorrect sitting posture": 1}
    assert db.get_posture_durations(pipe.session_id).get("Standing", 0) > 5
    assert db.get_sessions()[0]["ended_at"] is not None


def test_pipeline_no_person_status():
    pipe = AnalysisPipeline(AppConfig(), None, detector=FakeDetector(lambda t: []))
    res = pipe.process_frame(np.zeros((480, 640, 3), np.uint8), 0.0)
    assert res.status == "No person detected" and res.persons == []


def test_mirror_view_flips_display_but_not_the_analysis():
    """Mirror = like looking into a mirror (display only).  Postures/alerts must be identical either way."""
    people = lambda t: [make_pose(cx=0.5, legs="stand", arms="up")]
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[300:310, 10:30] = (255, 255, 255)                        # marker block on the LEFT of the raw frame
    results = {}
    for mirror in (False, True):
        pipe = AnalysisPipeline(AppConfig(), None, detector=FakeDetector(people), mirror=mirror)
        for i in range(30):
            res = pipe.process_frame(frame, i / FPS)
        results[mirror] = res
    assert [p.posture for p in results[True].persons] == [p.posture for p in results[False].persons] == ["Raising arms"]
    assert results[False].frame[305, 20].tolist() == [255, 255, 255]       # raw: marker on the left
    assert results[True].frame[305, 20].tolist() == [0, 0, 0]
    assert results[True].frame[305, 640 - 20].tolist() == [255, 255, 255]  # mirrored: marker on the right
    assert frame[305, 20].tolist() == [255, 255, 255], "input frame must not be modified"


def test_landmarks_outside_the_frame_are_not_trusted():
    from analysis.geometry import to_metric
    lm = to_image_norm(make_pose(cy=0.9))                          # hips inside, ankles far below the frame
    metric = to_metric(lm, 640, 480)
    assert metric[27, 3] == 0.0 and metric[23, 3] > 0.5


class FakeCap:
    def __init__(self): self.n = 0
    def read(self):
        import time; time.sleep(0.005); self.n += 1
        return True, np.full((4, 4, 3), self.n % 255, np.uint8)


def test_frame_grabber_always_returns_the_newest_frame():
    import time
    from utils.frame_grabber import FrameGrabber
    g = FrameGrabber(FakeCap()); g.start()
    seq, frame = g.wait_new(0, timeout=1.0)
    assert frame is not None
    time.sleep(0.1)                                                # analysis "too slow": frames pile up
    seq2, frame2 = g.wait_new(seq, timeout=1.0)
    assert seq2 - seq > 5, "stale frames must be skipped, not queued"
    g.stop()


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("PASS", name)
            except AssertionError as err:
                failed += 1; print("FAIL", name, err)
    sys.exit(1 if failed else 0)
