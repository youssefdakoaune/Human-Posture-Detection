# Human Pose Analysis and Detection System
Shenyang Aerospace University - Software Design and Implementation Project (Computer Science and Technology)

Desktop application that watches a webcam or video file, estimates human skeletons with MediaPipe,
classifies six postures/actions, raises alerts for abnormal posture patterns, and stores everything
in SQLite with statistics charts.  **Detections are experimental and not medical diagnoses.**

## Windows 11 installation
1. Install **Python 3.12 (64-bit)** from python.org; tick *Add python.exe to PATH*.
2. Open PowerShell in this folder:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
   `mediapipe==0.10.21` is pinned on purpose: newer releases removed the `mp.solutions` API.
3. Check the install: `pip install pytest` then `python -m pytest tests` (46 tests, no camera needed).
4. Run: `python main.py`

## Using the application
| Control | Action |
|---|---|
| Start webcam / Camera N | live analysis from the chosen camera |
| Open video | analyse a recorded file (played at natural speed) |
| Stop | end the session (alerts/segments are saved) |
| Multi-person switch | use the multi-person backend (set **before** starting) |
| Demo timers | shortens alert timers (prolonged sitting = 20 s) so every alert can be demonstrated |
| Mirror view | live webcam shown like a mirror (display only; analysis is unaffected). Videos are never mirrored |
| Fast / Balanced / Accurate | MediaPipe model size. *Balanced* is bundled; the others download once (see below) |
| Calibrate posture | while running: sit/stand naturally and upright for ~3 s so slouch thresholds adapt to YOU |

Bottom panel: *Alert history*, *Posture log* and *Statistics* (Matplotlib) read from `data/pose_events.db`.
Use "Refresh" and the scope menu (current/last session or all sessions).

**Multi-person first run:** the app downloads the 6 MB `pose_landmarker_lite.task` model into `data/`
(internet needed once).  Without internet it falls back to a HOG + per-crop pose detector
(weaker for seated people) and the *Backend* card shows which one is active.

**Fast/Accurate models:** pip only bundles the Balanced model. Selecting another one downloads it once
(8 s timeout); if the download host is unreachable the app uses Balanced. Manual install: download
`pose_landmark_lite.tflite` (Fast) or `pose_landmark_heavy.tflite` (Accurate) from
`https://storage.googleapis.com/mediapipe-assets/<file>` and copy it into
`venv\Lib\site-packages\mediapipe\modules\pose_landmark\`.

**Speed check:** `python tools/benchmark.py` prints ms per stage and FPS for every available model.

## Tuning thresholds
All thresholds live in `config.py`.  Override without editing code by creating `data/thresholds.json`:
```json
{"abnormal": {"prolonged_sitting_s": 2700}, "classifier": {"bend_angle_deg": 35}}
```

## Camera placement tips
Full body visible for standing/walking/squatting; a desk webcam showing head+torso works for sitting
(legs hidden => *Sitting*).  Good lighting; avoid backlighting; 1.5-3 m distance.

## Evaluate on recordings
`python tools/evaluate_video.py clip.mp4 --expected Standing` (add `--multi` for group clips).

## Project layout
See `docs/POSTURE_MATH.md` (formulas + tuning guide), `docs/CHANGELOG.md`, `docs/ARCHITECTURE.md` (modules + algorithms), `docs/TESTING.md` (procedures/results) and
`docs/REPORT_STRUCTURE.md` (university report outline).
