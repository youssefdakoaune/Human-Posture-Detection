"""Background thread: reads frames, runs the analysis pipeline, hands results to the GUI.

Keeping this off the Tk main loop means the interface never blocks during processing.
Messages put on the queue:  ("session", id) ("backend", name) ("frame", FrameResult)
                            ("error", text)  ("finished", None)
"""
import queue
import threading
import time
import traceback

import cv2

from config import AppConfig
from core.pipeline import AnalysisPipeline
from database.database_manager import DatabaseManager
from utils.frame_grabber import FrameGrabber
from utils.helpers import VideoSourceError, open_video_source


class VideoWorker(threading.Thread):
    def __init__(self, source, label: str, cfg: AppConfig, db: DatabaseManager,
                 multi_person: bool, out: "queue.Queue", mirror: bool = True):
        super().__init__(daemon=True)
        self.source, self.label, self.cfg, self.db = source, label, cfg, db
        self.multi_person, self.out, self.mirror = multi_person, out, mirror
        self._stop_evt = threading.Event()          # NB: Thread already owns `_stop`
        self._calibrate_evt = threading.Event()

    def request_calibration(self) -> None:
        self._calibrate_evt.set()

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        cap, pipeline, grabber = None, None, None
        try:
            cap = open_video_source(self.source, self.cfg.detector.frame_width, 480, self.cfg.detector.camera_fourcc)
            is_file = not isinstance(self.source, int)
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if src_fps < 1 or src_fps > 240:
                src_fps = 30.0
            # mirror only live webcams: recorded videos are shown exactly as recorded
            pipeline = AnalysisPipeline(self.cfg, self.db, self.multi_person, self.label,
                                        mirror=self.mirror and not is_file)
            if not is_file and self.cfg.detector.use_frame_grabber:
                grabber = FrameGrabber(cap)
                grabber.start()
            seq = 0
            self.out.put(("session", pipeline.session_id))
            self.out.put(("backend", pipeline.backend_name))
            start, index, failures = time.monotonic(), 0, 0
            while not self._stop_evt.is_set():
                if self._calibrate_evt.is_set():
                    self._calibrate_evt.clear()
                    pipeline.calibrate()
                if grabber is not None:                         # newest frame, capture overlapped with inference
                    seq, frame = grabber.wait_new(seq)
                    if frame is None:
                        if grabber.failures > 60:
                            raise VideoSourceError("The camera stopped delivering frames.")
                        continue
                else:
                    ok, frame = cap.read()
                    if not ok:
                        if is_file:
                            break                               # end of video
                        failures += 1
                        if failures > 60:
                            raise VideoSourceError("The camera stopped delivering frames.")
                        time.sleep(0.02)
                        continue
                    failures = 0
                h, w = frame.shape[:2]
                if w > self.cfg.detector.frame_width:           # downscale for real-time speed
                    frame = cv2.resize(frame, (self.cfg.detector.frame_width,
                                               int(h * self.cfg.detector.frame_width / w)),
                                       interpolation=cv2.INTER_AREA)
                # video files use video time so thresholds mean the same as on a live camera
                t = index / src_fps if is_file else time.monotonic() - start
                self.out.put(("frame", pipeline.process_frame(frame, t)))
                index += 1
                if is_file:                                     # play files at natural speed
                    delay = start + index / src_fps - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
        except VideoSourceError as err:
            self.out.put(("error", str(err)))
        except Exception as err:                                # never let the thread die silently
            traceback.print_exc()
            self.out.put(("error", f"Unexpected error: {err}"))
        finally:
            if grabber is not None:
                grabber.stop()
                grabber.join(timeout=1.0)
            if cap is not None:
                cap.release()
            if pipeline is not None:
                pipeline.close()
            self.out.put(("finished", None))
