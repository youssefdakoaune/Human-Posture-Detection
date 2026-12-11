# University Project Report - Suggested Structure
**Title:** Human Pose Analysis and Detection System - Shenyang Aerospace University, Computer Science and Technology

1. **Abstract** (150-250 words) and keywords: pose estimation, MediaPipe, posture analysis, fall detection.
2. **Introduction** - background (office ergonomics, rehabilitation, training), problem statement, objectives, scope, ethical note (not a medical device).
3. **Related Work / Technology Survey** - OpenPose, MoveNet, MediaPipe Pose/BlazePose; single vs multi-person estimation; rule-based vs learned posture classifiers; fall-detection approaches.
4. **Requirements Analysis** - the six functional requirements, non-functional requirements (real time, responsiveness, configurability, persistence), use-case diagram, user stories.
5. **System Design** - architecture diagram (see `docs/ARCHITECTURE.md`), module responsibilities, data flow, threading model, database ER diagram (sessions, posture_segments, alerts), GUI wireframe.
6. **Algorithm Design** - normalisation, features, classification rules, walking analysis, abnormal-event state machines, tracker, with formulas and flowcharts.
7. **Implementation** - environment and versions, module-by-module description, key code excerpts, MediaPipe 0.10.21 `mp.solutions` compatibility, multi-person backend decision.
8. **Testing and Evaluation** - test plan, unit tests, scenario tests (table from `docs/TESTING.md`), accuracy/false-alert/FPS results, confusion matrix, threshold tuning.
9. **Discussion** - limitations (2-D ambiguity of squat vs sit, camera angle, HOG fallback), failure analysis, privacy considerations.
10. **Conclusion and Future Work** - 3-D pose, learned classifier from collected data, better tracking (re-identification), mobile/edge deployment, notification channels.
11. **References** - MediaPipe documentation, BlazePose paper, OpenCV, CustomTkinter, SQLite, relevant fall-detection literature.
12. **Appendices** - installation guide, user manual with screenshots, configuration reference, full test logs, source listing.
