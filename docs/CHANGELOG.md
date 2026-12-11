# Change log - testing-feedback release

| # | Request | Change | Files |
|---|---|---|---|
| 1 | Reversed camera | Mirror view for live webcams (switch, default on). The frame is flipped **for display only**; landmarks are analysed un-mirrored, drawn with x -> 1-x, text written after the flip. Videos are never mirrored. | `core/pipeline.py`, `detection/drawing.py`, `interface/video_worker.py`, `interface/dashboard.py`, `config.py` |
| 2 | Extreme back bending | New posture **Extreme Back Bending** from fused geometric cues (trunk tilt, foreshortening, head drop, forward head) with an agreement rule; per-person *Calibrate posture* button | `analysis/back_posture.py` (new), `analysis/posture_classifier.py`, `config.py` |
| 3 | Fewer Unknown | upper-body mode (hips hidden / outside frame), single-side pairing, knees-only sitting test, 1 s hold on drop-outs, new *Lying down* posture, out-of-frame landmarks distrusted | `analysis/geometry.py`, `analysis/posture_classifier.py` |
| 3b | Alerts | Extreme Back Bending raises the existing "excessive bending" alert; slouching in a chair no longer resets the prolonged-sitting timer; slouch reason in "incorrect sitting" | `analysis/abnormal_detector.py` |
| 4 | Speed | webcam captured in its own thread (newest frame only), MJPG + 1-frame buffer, no per-frame image-object churn, GUI widgets redrawn only when their value changes, model selector (Fast/Balanced/Accurate) with guarded download, FPS + detect-ms display, `tools/benchmark.py` | `utils/frame_grabber.py` (new), `utils/helpers.py`, `detection/model_manager.py` (new), `detection/pose_detector.py`, `interface/*`, `tools/benchmark.py` (new) |
| 5 | Tests | 16 new tests (nine requested postures, mirroring, calibration, grabber, mirror display); 3 outdated tests updated | `tests/` |

## Behaviour differences you will notice
* A forward bend of **>= 60 deg** is now *Extreme Back Bending*; 40-60 deg remains *Forward bending*.
* The old threshold `bend_front_width` is replaced by the foreshortening angle (see `docs/POSTURE_MATH.md`).
* `excessive_bend_deg` / `excessive_bend_front_width` were removed from `AbnormalThresholds`
  (now `extreme_bend_deg` in `ClassifierThresholds`). Old `data/thresholds.json` entries are ignored safely.
* MediaPipe's *Fast* and *Accurate* models are not bundled with pip; selecting them downloads the model once
  (8 s timeout) and falls back to *Balanced* when unreachable.
