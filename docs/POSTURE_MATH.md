# Posture mathematics and thresholds

Nothing here is "an angle I picked": each threshold is tied to a measurable quantity, a published
ergonomic limit or a per-person reference, and every value is in `config.py` (`ClassifierThresholds`).
The values are **starting points to be tuned by testing**; the *Calibrate posture* button replaces the
two body-proportion references with measurements of the actual person.

## 1. Coordinates
MediaPipe gives x,y in [0,1] per axis (x relative to width, y to height). Multiplying x by width/height
removes the aspect-ratio distortion (`to_metric`). Landmarks that MediaPipe extrapolated **outside the
image** (e.g. hips under a desk webcam's frame) get visibility 0 - they are guesses, not measurements.

Normalisation (`normalize`): origin = hip midpoint **H**, unit = torso length **L = |S - H|**, where **S** is
the shoulder midpoint. All features are therefore independent of camera distance and position.
Image y points down.  Partial visibility:
* *full mode*: >=1 shoulder and >=1 hip visible (a single visible side is paired shoulder+hip of the same side).
* *upper mode*: both shoulders visible, hips not: L is **estimated** as `ref_torso_ratio x shoulder width`; tilt
  from vertical is then unknown (NaN) and only head-based cues are used.
* otherwise `Unknown` (a drop-out shorter than `hold_unknown_s` keeps the last posture).

## 2. Cues
Let s = (sx, sy) = S in normalised coordinates, W = shoulder width / L.

| Cue | Formula | Meaning |
|---|---|---|
| Trunk tilt | `theta_t = atan2(abs(sx), -sy)` | angle between hip->shoulder vector and vertical (side view: true forward bend) |
| Foreshortening tilt | `rho = L/W`;  `theta_f = arccos(min(1, rho/rho0))` | a trunk leaning toward the camera projects to `L = L0 cos(theta)`; `rho0 = ref_torso_ratio` (~1.3 upright) |
| Estimated tilt | `tilt = max(theta_t, theta_f)` | used for the bend bands (keeps the previous behaviour for lateral lean) |
| Head drop | `h = (S_y - nose_y)/W`, compared to `h0 = ref_head_ratio` | head sinking toward the shoulder line (front view) |
| Forward head | `phi = angle(ear - S, vertical)`;  craniovertebral angle `CVA = 90 - phi` | ear forward of the shoulder (side view) |
| View factor | `v = clip((0.75 - W)/(0.75 - 0.35), 0, 1)` | 0 = front, 1 = side (front W~0.77, side W~0.1-0.35) |

Rotating the body about the vertical axis shrinks W, which *raises* rho, so `arccos` is clipped to 0: turning
sideways cannot fake a forward bend.

## 3. Bands (trunk tilt)
| Tilt | Meaning | Source of the limit |
|---|---|---|
| < 20 deg | upright | ISO 11226 style trunk-inclination "acceptable" limit |
| 20-40 deg | slight forward lean | still Standing/Sitting (can trigger the "incorrect sitting" alert at 25 deg) |
| 40-60 deg | **Forward bending** | conditional zone of the same guideline |
| >= 60 deg | **Extreme Back Bending** | guideline "not recommended" limit |

## 4. Slouch while sitting (evidence fusion)
Each cue is mapped with `ramp(x, ok, bad) = clip((x-ok)/(bad-ok), 0, 1)`:

| Cue c_i | ok -> bad | weight w_i |
|---|---|---|
| trunk tilt | 20 -> 50 deg | `0.35 * v` |
| foreshortening tilt | 20 -> 50 deg | `0.30 * (1-v)` |
| head drop (h/h0) | 0.85 -> 0.45 | `0.35 * (1-v)` |
| forward head (phi) | 30 -> 55 deg (CVA 60 -> 35) | `0.30 * v` |

`score = sum(w_i c_i) / sum(w_i)` over the cues that can be measured. In a **sitting context** the posture
is *Extreme Back Bending* only if `score >= 0.60` **and** at least 2 cues are >= 0.5 (**agreement**). If only
one cue is measurable (desk webcam, hips hidden) it must be >= 0.85. Weights depend on the view because some
cues are meaningless in the other view (e.g. forward tilt cannot be seen from the front; lateral lean is not
slouching). `score` between 0.35 and 0.60 is "slight slouch" and feeds the incorrect-sitting alert.

Why normal sitting is not flagged: upright sitting gives all cues ~0; a relaxed lean gives one or two weak
cues (score < 0.35); only several independent cues rising together reach the extreme region.

## 5. Sitting vs squatting vs lying
* legs visible: sitting = both knees < 150 deg and hip-ankle drop < 1.6 L; squatting = knee < 85 deg and drop < 1.0 L
* only knees visible: thigh drop (knee_y - hip_y) < 0.6 L => sitting
* legs hidden: sitting is assumed (`assume_sitting_if_legs_hidden`)
* lying: tilt >= 65 deg and legs flat (hip->ankle >= 60 deg from vertical, or body box width/height >= 1.4)

## 6. Mirror view
The picture is flipped for display only. Landmarks are analysed on the **original** frame, so MediaPipe's
anatomical left/right labels stay correct; for drawing, x -> 1 - x and the text is written after the flip so
it is not mirrored. The classifier is symmetric (both sides, left-right differences by sign only) and a test
feeds mirrored landmarks (x flipped, labels swapped) to prove identical results.

## 7. Tuning guide
| Symptom | Change |
|---|---|
| normal sitting reported as Extreme Back Bending | press *Calibrate posture* while sitting naturally; raise `slouch_score_extreme`; raise `slouch_head_bad`/lower `slouch_head_ok` |
| real slouch missed | lower `slouch_score_extreme`; lower `slouch_single_cue_min`; check camera height/angle |
| forward bends too sensitive | raise `bend_angle_deg` / `extreme_bend_deg` |
| standing person at a desk labelled Sitting | set `assume_sitting_if_legs_hidden: false` (hips-hidden poses become Unknown) |
| `ref_torso_ratio` wrong for the camera | calibrate (front view, hips visible) or edit the value |
