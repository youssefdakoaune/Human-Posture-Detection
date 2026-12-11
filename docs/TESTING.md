# Testing Procedures and Results

## A. Automated tests (run: `python -m pytest tests`)
Synthetic skeletons (`tests/synthetic.py`) reproduce each situation without a camera.

| Area | What is verified | Result |
|---|---|---|
| Geometry | angle maths; normalisation invariant to position and size; missing landmarks -> None | pass |
| Classification | standing, sitting (legs visible / hidden), forward bending, squatting, raising arms, walking (needs temporal motion), low visibility -> Unknown, configurable thresholds | pass |
| Abnormal alerts | prolonged sitting (single alert, ends after break), short sitting no alert, incorrect sitting needs duration, good sitting no alert, excessive bending, momentary bend ignored, fall detected once, quick sit / quick bend NOT a fall, sudden movement, normal walking no alerts | pass |
| Tracking | IDs stay stable when two people cross; lost person removed and re-enters with a new ID | pass |
| Database | sessions, segments, alerts, duration queries | pass |
| Pipeline | two people (one leaning sitter, one stander): correct postures per ID, alert only for the sitter, rows stored; no-person status | pass |
| Stage 1 | `mp.solutions` available, blank frame -> no person, missing file -> clear error | pass |

### A2. Testing-feedback release (new)
| # | Requested situation | Automated check (synthetic skeletons) | Result |
|---|---|---|---|
| 1 | Standing | Standing | pass |
| 2 | Sitting upright | side view (legs bent) and desk webcam (hips hidden) -> Sitting | pass |
| 3 | Sitting, slightly bent back | Sitting, slouch score < 0.6 (not extreme) | pass |
| 4 | Sitting, extreme slouch | side view, desk webcam (head sunk) and laptop view (leaning to camera) -> Extreme Back Bending | pass |
| 5 | Squatting | Squatting | pass |
| 6 | Raising both arms | both -> Raising arms; one arm -> not | pass |
| 7 | Walking | Walking from ankle swing over time | pass |
| 8 | Forward bending | 10 deg Standing, 30 deg Standing, 50 deg Forward bending, 75 deg Extreme, leaning to camera -> Forward bending | pass |
| 9 | Partially hidden landmarks | hips hidden, one side hidden, ankles hidden, all hidden -> Unknown after 1 s hold | pass |
| - | Mirror | mirrored landmarks (x flipped + L/R swapped) give identical postures; display flipped, input untouched | pass |
| - | Calibration | naturally low head ratio: false alarm before, correct after calibration | pass |
| - | Alerts | slouching -> one excessive-bending alert, prolonged-sitting timer keeps running | pass |
| - | Capture thread | stale frames are skipped, newest delivered | pass |

Total: **46 tests, 46 passed** (Linux sandbox, Python 3.12, mediapipe 0.10.21, numpy 1.26).
**Caveat:** synthetic skeletons are idealised; the thresholds still need confirmation on real recordings
(procedure C below, now with *Extreme Back Bending* and *Lying down* as extra expected labels).

## B. Checks performed with real components (sandbox, no camera)
| Check | Result |
|---|---|
| Real MediaPipe Pose on a real portrait photo | person detected, skeleton drawn, label *Sitting* (legs out of frame), ~31 ms/frame on a CPU (~30 FPS) |
| Full GUI under a virtual display (Xvfb) with a fake 2-person detector | window renders; both people labelled; alert banner, notification, DB row and chart appear |
| Multi-person factory without internet | falls back to HOG backend with a warning (works on blank frame) |
| `tools/evaluate_video.py` on a person-free clip | runs; 0% detection, ~54 FPS |
| Real photo, new classifier, mirror off/on | same posture either way; MediaPipe detect ~17 ms, analysis ~0.3 ms per frame (sandbox CPU) |
| GUI display update cost (Xvfb) | 4.7 ms -> 2.6 ms per frame after caching widget updates |

**Not verified in the sandbox (no camera / model host unreachable):** live webcam capture on Windows,
`PoseLandmarker` multi-person backend (needs the model download), accuracy on real people.

## C. Manual test procedure on real people (to be performed and recorded by the student)
For each scenario record a 20-30 s clip (or run live) and run
`python tools/evaluate_video.py clip.mp4 --expected <Label>`.

| # | Scenario | Expected | Procedure notes | Accuracy % | False alerts | FPS | Notes |
|---|---|---|---|---|---|---|---|
| 1 | Standing | Standing | full body, facing camera | | | | |
| 2 | Sitting | Sitting | desk webcam | | | | |
| 3 | Bending forward | Forward bending | side view recommended | | | | |
| 4 | Squatting | Squatting | go below parallel, full body | | | | |
| 5 | Walking | Walking | walk across the frame, 3+ steps | | | | |
| 6 | Raising arms | Raising arms | both arms above shoulders | | | | |
| 7 | Prolonged sitting | alert after the timer | use *Demo timers* (20 s) | | | | |
| 8 | Fall-like movement | Potential fall alert | on a mat; fast drop, stay down 2 s | | | | |
| 9 | Several people | separate IDs/labels | enable Multi-person; 2-3 people | | | | |
| 10 | Leaning/slouching while seated | incorrect-sitting alert | | | | | |

Metrics: accuracy = correct person-frames / scored person-frames (first second ignored); false alerts = alerts
raised that the scenario should not produce; reliability = detection rate (frames with a person); speed = FPS.
Tune `config.py` thresholds if results are poor and record before/after.
