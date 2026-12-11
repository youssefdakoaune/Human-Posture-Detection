"""Stage 8: measure accuracy, false alerts and speed on a recorded test video.

    python tools/evaluate_video.py walking.mp4 --expected Walking
    python tools/evaluate_video.py group.mp4 --multi
Outputs: detection rate, posture distribution, accuracy vs the expected label, processing FPS,
and every alert raised (false alerts = alerts you did not intend in that recording).
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from config import AppConfig
from core.pipeline import AnalysisPipeline


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--expected", help="ground-truth posture for the whole clip, e.g. Sitting")
    ap.add_argument("--multi", action="store_true", help="multi-person backend")
    ap.add_argument("--demo", action="store_true", help="short alert timers")
    ap.add_argument("--warmup", type=float, default=1.0, help="seconds ignored at the start")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Cannot open {args.video}"); return 1
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cfg = AppConfig.demo() if args.demo else AppConfig.load()
    pipe = AnalysisPipeline(cfg, None, args.multi, args.video)
    frames = detected = correct = scored = 0
    posture_counts, alerts, max_people = Counter(), Counter(), 0
    started = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        w = cfg.detector.frame_width
        if frame.shape[1] > w:
            frame = cv2.resize(frame, (w, int(frame.shape[0] * w / frame.shape[1])))
        res = pipe.process_frame(frame, frames / src_fps)
        frames += 1
        detected += bool(res.persons)
        max_people = max(max_people, len(res.persons))
        for ev in res.new_events:
            if ev.kind == "start":
                alerts[(ev.person_id, ev.alert_type.value)] += 1
        if frames / src_fps >= args.warmup:
            for p in res.persons:
                posture_counts[p.posture] += 1
                if args.expected:
                    scored += 1
                    correct += p.posture.lower() == args.expected.lower()
    elapsed = time.perf_counter() - started
    pipe.close()
    print(f"Frames: {frames}   processing speed: {frames / elapsed:.1f} FPS   backend: {pipe.backend_name}")
    print(f"Frames with a person: {detected} ({100 * detected / max(frames, 1):.0f}%)   max people: {max_people}")
    print("Posture distribution:", dict(posture_counts))
    if args.expected and scored:
        print(f"Accuracy vs '{args.expected}': {100 * correct / scored:.1f}% ({correct}/{scored} person-frames)")
    print("Alerts raised (person, type):", dict(alerts) or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
