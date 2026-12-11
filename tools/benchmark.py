"""Measure real-time speed on YOUR machine: python tools/benchmark.py [--video clip.mp4] [--frames 150]

Runs the full pipeline (detection + tracking + classification + alerts) on a webcam or video and
prints milliseconds per stage and FPS for each available MediaPipe model (Fast / Balanced / Accurate).
Models other than Balanced are downloaded once (8 s timeout, skipped if unreachable).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from config import AppConfig
from core.pipeline import AnalysisPipeline
from detection.model_manager import resolve_complexity
from utils.helpers import VideoSourceError, open_video_source


def run(source, complexity: int, frames: int):
    cfg = AppConfig.load()
    cfg.detector.model_complexity = complexity
    cap = open_video_source(source, cfg.detector.frame_width, 480, cfg.detector.camera_fourcc)
    pipe = AnalysisPipeline(cfg, None, False, "benchmark")
    det, ana, n, t_all = 0.0, 0.0, 0, None
    for i in range(frames + 10):
        ok, frame = cap.read()
        if not ok:
            break
        w = cfg.detector.frame_width
        if frame.shape[1] > w:
            frame = cv2.resize(frame, (w, int(frame.shape[0] * w / frame.shape[1])), interpolation=cv2.INTER_AREA)
        if i == 10:
            t_all = time.perf_counter()          # skip 10 warm-up frames
        r = pipe.process_frame(frame, i / 30.0)
        if i >= 10:
            det, ana, n = det + r.detect_ms, ana + r.analysis_ms, n + 1
    elapsed = time.perf_counter() - (t_all or time.perf_counter())
    cap.release(); pipe.close()
    return det / max(n, 1), ana / max(n, 1), n / max(elapsed, 1e-9)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video"); ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--frames", type=int, default=150)
    args = ap.parse_args()
    source = args.video if args.video else args.camera
    print(f"{'model':<14}{'detect ms':>11}{'analysis ms':>13}{'FPS':>8}")
    for name, c in (("Fast (0)", 0), ("Balanced (1)", 1), ("Accurate (2)", 2)):
        if resolve_complexity(c) != c:
            print(f"{name:<14}  not available (model not downloaded)"); continue
        try:
            d, a, fps = run(source, c, args.frames)
            print(f"{name:<14}{d:>11.1f}{a:>13.2f}{fps:>8.1f}")
        except VideoSourceError as err:
            print(err); break
