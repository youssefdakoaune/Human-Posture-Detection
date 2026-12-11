"""Stage 7: multi-person tracking.

Gives every person a persistent ID so that posture history and alerts are never mixed up.
Matching: each existing track predicts its next centre from its last velocity; detections are
assigned greedily by lowest cost, where cost combines centre distance (in body sizes),
bounding-box overlap and size similarity.  Unmatched detections start new tracks; tracks
unseen for `max_age_s` are dropped and reported so their state can be closed cleanly.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import TrackerConfig


@dataclass
class Track:
    track_id: int
    landmarks: np.ndarray            # (33,4) normalised image coordinates
    bbox: np.ndarray                 # x1,y1,x2,y2 normalised
    center: np.ndarray
    last_seen: float
    hits: int = 1
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    updated: bool = True             # matched in the latest update


def landmarks_bbox(lm: np.ndarray, min_vis: float = 0.3) -> Optional[np.ndarray]:
    pts = lm[lm[:, 3] >= min_vis, :2]
    if len(pts) < 4:
        return None
    return np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()])


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _diag(b: np.ndarray) -> float:
    return float(max(np.hypot(b[2] - b[0], b[3] - b[1]), 0.05))


class PersonTracker:
    def __init__(self, cfg: Optional[TrackerConfig] = None):
        self.cfg = cfg or TrackerConfig()
        self._tracks: Dict[int, Track] = {}
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: List[np.ndarray], t: float) -> Tuple[List[Track], List[int]]:
        """Returns (confirmed tracks seen in this frame, ids of tracks that were dropped)."""
        dets = self._prepare(detections)
        pairs = []
        for tid, tr in self._tracks.items():
            dt = max(t - tr.last_seen, 0.0)
            pred = tr.center + tr.velocity * min(dt, 0.5)
            for j, (lm, box, ctr) in enumerate(dets):
                dist = np.linalg.norm(pred - ctr) / _diag(tr.bbox)
                if dist > self.cfg.gate:
                    continue
                size = abs(np.log(_diag(box) / _diag(tr.bbox)))
                cost = dist * (1.0 - 0.5 * iou(tr.bbox, box)) + 0.5 * size
                pairs.append((cost, tid, j))
        pairs.sort(key=lambda p: p[0])

        used_t, used_d = set(), set()
        for tr in self._tracks.values():
            tr.updated = False
        for cost, tid, j in pairs:
            if tid in used_t or j in used_d:
                continue
            used_t.add(tid); used_d.add(j)
            lm, box, ctr = dets[j]
            tr = self._tracks[tid]
            dt = t - tr.last_seen
            if dt > 1e-6:
                tr.velocity = 0.5 * tr.velocity + 0.5 * (ctr - tr.center) / dt
            tr.landmarks, tr.bbox, tr.center = lm, box, ctr
            tr.last_seen, tr.hits, tr.updated = t, tr.hits + 1, True
        for j, (lm, box, ctr) in enumerate(dets):
            if j not in used_d:
                self._tracks[self._next_id] = Track(self._next_id, lm, box, ctr, t)
                self._next_id += 1

        removed = [tid for tid, tr in self._tracks.items() if t - tr.last_seen > self.cfg.max_age_s]
        for tid in removed:
            del self._tracks[tid]
        active = [tr for tr in self._tracks.values() if tr.updated and tr.hits >= self.cfg.min_hits]
        return sorted(active, key=lambda tr: tr.track_id), removed

    def _prepare(self, detections):
        """Compute boxes, drop unusable skeletons and duplicate detections of one person."""
        items = []
        for lm in detections:
            box = landmarks_bbox(lm)
            if box is not None:
                items.append((lm, box, np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])))
        items.sort(key=lambda it: -(it[1][2] - it[1][0]) * (it[1][3] - it[1][1]))
        kept = []
        for it in items:
            if all(iou(it[1], k[1]) < self.cfg.duplicate_iou for k in kept):
                kept.append(it)
        return kept
