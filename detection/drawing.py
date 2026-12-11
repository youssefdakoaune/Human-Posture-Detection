"""Skeleton + label drawing shared by all backends."""
from typing import List, Sequence

import cv2
import mediapipe as mp
import numpy as np

CONNECTIONS = list(mp.solutions.pose.POSE_CONNECTIONS)
PALETTE = [(80, 220, 100), (255, 170, 60), (60, 160, 255), (230, 90, 220), (80, 230, 230), (190, 190, 190)]


def color_for(track_id: int):
    return PALETTE[(track_id - 1) % len(PALETTE)]


def draw_person(frame: np.ndarray, lm: np.ndarray, track_id: int, lines: Sequence[str],
                alert: bool, min_vis: float = 0.5) -> None:
    h, w = frame.shape[:2]
    color = (40, 40, 255) if alert else color_for(track_id)
    pts = [(int(x * w), int(y * h)) for x, y in lm[:, :2]]
    ok = lm[:, 3] >= min_vis
    for a, b in CONNECTIONS:
        if ok[a] and ok[b]:
            cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        if ok[i]:
            cv2.circle(frame, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
    vis_pts = [p for p, o in zip(pts, ok) if o]
    if vis_pts:
        x = min(p[0] for p in vis_pts)
        y = max(14 + 18 * len(lines), min(p[1] for p in vis_pts))
        for k, text in enumerate(lines):
            cv2.putText(frame, text, (max(2, x), y - 8 - 18 * (len(lines) - 1 - k)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, text, (max(2, x), y - 8 - 18 * (len(lines) - 1 - k)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def draw_overlay(frame: np.ndarray, status: str, fps: float, alerts: List[str],
                 detail: str = "", notice: str = "") -> None:
    h, w = frame.shape[:2]
    ok = status.startswith("Detected")
    cv2.putText(frame, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 0) if ok else (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}" + (f"  (detect {detail})" if detail else ""), (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
    if notice:
        cv2.putText(frame, notice, (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2, cv2.LINE_AA)
    for k, text in enumerate(alerts[:2]):
        y0 = h - 10 - 28 * (k + 1) + 28
        cv2.rectangle(frame, (0, y0 - 22), (w, y0 + 4), (0, 0, 180), -1)
        cv2.putText(frame, "ALERT: " + text[:75], (8, y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
