# Software Architecture and Algorithms

## 1. Module overview
```
main.py                      entry point -> interface.Dashboard
config.py                    all thresholds (dataclasses, JSON override)
detection/
  pose_detector.py           single-person MediaPipe Pose (mp.solutions.pose)
  multi_pose_detector.py     multi-person backends: PoseLandmarker, HOG+crop fallback
  factory.py                 picks backend, falls back gracefully
  person_tracker.py          persistent person IDs
  drawing.py                 skeleton / labels / overlay
analysis/
  geometry.py                landmark indices, normalisation (full / upper-body mode), angles
  back_posture.py            slouch evidence fusion (see POSTURE_MATH.md)
  posture_classifier.py      6 postures, per-person, temporal smoothing + walking
  abnormal_detector.py       5 alert types with debouncing (no duplicate alerts)
core/pipeline.py             detection -> tracking -> analysis -> logging -> drawing (no GUI code)
database/database_manager.py SQLite (sessions, posture_segments, alerts), thread-safe
interface/                   dashboard.py, video_panel.py, statistics_panel.py, video_worker.py
utils/helpers.py             FPS counter, video-source opening with error handling
tools/evaluate_video.py      accuracy / FPS / alert evaluation on recordings
tests/                       46 automated tests + GUI smoke test
```
Dataflow per frame: `VideoWorker (thread) -> AnalysisPipeline.process_frame -> queue -> Dashboard._poll (Tk after())`.
The GUI never runs analysis, so it does not block.  Detection, classification, alerting, storage and
interface are separate modules with one-directional dependencies.

## 2. Algorithms
**Coordinate normalisation (Stage 2).** Landmarks (x,y in [0,1]) are scaled by the aspect ratio so angles are
undistorted, then translated so the mid-hip is the origin and divided by the torso length (mid-shoulder to
mid-hip).  Features are therefore independent of camera distance and position.  Poses whose shoulders or hips
have visibility < 0.5 are not classified (label *Unknown*).

**Features.** Torso inclination from vertical, shoulder tilt, shoulder width / torso length (front-view foreshortening),
knee angle (hip-knee-ankle, max over visible legs), hip-to-ankle drop (torso units), wrist-above-shoulder,
nose-to-shoulder height / shoulder width (head drop).

**Classification (Stage 3).** Priority: Raising arms (both wrists above shoulders by a margin) > Forward bending
(torso tilt > 40 deg, or front-view torso shortening) > Squatting (knee < 85 deg and hips near ankle height) >
Sitting (both knees < 150 deg with hips low, or legs not visible = desk camera) > Walking > Standing.
*(Superseded by the updated rule order in `docs/POSTURE_MATH.md`: Raising arms > Squatting > Lying down > Extreme Back Bending > Forward bending > Sitting > Walking > Standing.)*
Per-frame labels are smoothed by a majority vote over 7 frames; the vote share is reported as confidence.

**Walking (temporal).** Left-minus-right ankle offsets (x and y) are buffered for 2 s.  Walking = peak-to-peak
swing >= 0.25 torso lengths and >= 2 sign changes (dead-band 0.06) - i.e. the legs repeatedly swap sides.

**Abnormal detection (Stage 4).** Every condition passes through a `Debounced` state machine (onset, release,
cooldown), producing one *start* and one *end* event per continuous episode.
| Alert | Condition |
|---|---|
| Prolonged sitting | Sitting continuously for 30 min (breaks shorter than 2 min do not reset) |
| Incorrect sitting | while sitting: lean > 25 deg, shoulder tilt > 12 deg or head dropped, for 5 s |
| Excessive bending | torso tilt > 60 deg (or strong front-view shortening) for 3 s |
| Potential fall | hips drop > 1.5 torso/s, net drop >= 0.6 torso, then horizontal body and still for 1 s; ends after 2 s upright |
| Sudden movement | smoothed body-centre speed > 4 torso/s (>= 0.1 s), 5 s cooldown, suppressed during a fall |

**Multi-person (Stage 7).** `mp.solutions.pose` is single-person by design - it returns one skeleton per frame -
so it cannot satisfy the multi-person requirement.  The system therefore uses MediaPipe Tasks `PoseLandmarker`
(num_poses up to 4), with a HOG + per-crop fallback.  `PersonTracker` assigns persistent IDs (velocity-predicted
centre distance, box overlap, size similarity; greedy assignment; dropped after 1.5 s unseen).  Classifier and
abnormal-detector instances are stored per track ID, so one person's posture or alerts cannot be assigned to another.

**Logging (Stage 6).** Posture segments (person, posture, start, end, duration; long postures are stored in 30 s
chunks) and alerts (type, severity, description, timestamp, duration) are written to SQLite; Matplotlib charts show
time per posture and alert counts.

## 3. Known limitations
* Rule-based 2-D heuristics: parallel squat (knee ~90 deg) is indistinguishable from sitting; sitting without
  visible legs is assumed; standing with legs out of view is labelled Sitting (switchable in config).
* Side/front camera angles change foreshortening; thresholds were set heuristically and should be tuned.
* Fall detection is a heuristic indication; lying down deliberately after a fast descent could trigger it.
* The HOG fallback misses many seated people; PoseLandmarker is recommended.
* People overlapping heavily can still swap IDs.
