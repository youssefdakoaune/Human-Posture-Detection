"""Headless GUI smoke test (run under Xvfb on Linux, or just on Windows to watch it).

Plays a blank 12 s video through the REAL worker/pipeline/GUI with a fake two-person detector
(one person sits leaning -> incorrect-sitting alert; one stands) and saves a screenshot.
Usage:  xvfb-run -s "-screen 0 1400x950x24" python tests/gui_smoke.py shot.png
"""
import sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import core.pipeline as pipeline_module
from tests.synthetic import make_pose, to_image_norm
from tests.test_system import FakeDetector

shot = sys.argv[1] if len(sys.argv) > 1 else "gui_shot.png"
tmp = Path(tempfile.mkdtemp())
video = str(tmp / "blank.mp4")
vw = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
for _ in range(360):
    vw.write(np.full((480, 640, 3), 30, np.uint8))
vw.release()

people = lambda t: [make_pose(cx=0.4, legs="hidden", incline=32), make_pose(cx=1.0, legs="stand")]
pipeline_module.create_detector = lambda multi, cfg: FakeDetector(people)

from interface.dashboard import Dashboard
app = Dashboard(db_path=tmp / "gui.db")
app.demo_switch.select(); app.multi_switch.select()
app._start(video, "blank test video")
end = time.time() + 9
while time.time() < end:
    app.update_idletasks(); app.update(); time.sleep(0.01)
app._refresh_tables(); app.tabs.set("Statistics"); app.update()
time.sleep(0.5); app.update()
try:
    from PIL import ImageGrab
    ImageGrab.grab(xdisplay=None).save(shot); print("screenshot saved", shot)
except Exception as err:
    print("screenshot failed:", err)
print("alerts logged:", app.db.get_alert_counts(app.session_id))
app._on_close()
