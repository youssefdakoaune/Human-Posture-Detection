"""Stage 5: main CustomTkinter window.

The window only displays results; all analysis runs in `VideoWorker`.  The GUI polls the
worker's queue every few milliseconds with `after()`, so it never blocks.
"""
import queue
import time
from tkinter import filedialog, messagebox

import customtkinter as ctk

from config import DB_PATH, AppConfig
from database.database_manager import DatabaseManager
from interface.statistics_panel import AlertHistory, PostureLog, StatisticsPanel, style_treeview
from interface.video_panel import VideoPanel
from interface.video_worker import VideoWorker
from utils.helpers import fmt_seconds

DISCLAIMER = "Experimental rule-based detection - not a medical diagnosis."
QUALITY = {"Balanced (default)": 1, "Fast (lite model)": 0, "Accurate (heavy)": 2}


class Dashboard(ctk.CTk):
    def __init__(self, db_path=DB_PATH):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")
        self.title("Human Pose Analysis and Detection System")
        self.geometry("1320x880")
        self.minsize(1100, 740)
        self.db = DatabaseManager(db_path)
        self.worker = None
        self.messages: "queue.Queue" = queue.Queue()
        self.session_id = None
        self._last_stats = 0.0
        self._last_fps_update = 0.0
        self._cache = {}                    # widget -> last value shown (Tk redraws are expensive; skip no-ops)
        style_treeview()
        self._build_toolbar()
        self._build_main()
        self._build_bottom()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._refresh_tables()
        self.after(15, self._poll)

    # ------------------------------------------------------------------ layout
    def _build_toolbar(self) -> None:
        bar = ctk.CTkFrame(self, corner_radius=10)
        bar.pack(fill="x", padx=10, pady=(10, 4))
        self.btn_cam = ctk.CTkButton(bar, text="Start webcam", width=130, command=self._start_webcam)
        self.btn_video = ctk.CTkButton(bar, text="Open video", width=120, command=self._open_video)
        self.btn_stop = ctk.CTkButton(bar, text="Stop", width=90, fg_color="#b3261e", hover_color="#8c1d18",
                                      command=self._stop, state="disabled")
        for b in (self.btn_cam, self.btn_video, self.btn_stop):
            b.pack(side="left", padx=(8, 0), pady=8)
        self.camera_index = ctk.CTkOptionMenu(bar, values=["Camera 0", "Camera 1", "Camera 2"], width=100)
        self.camera_index.pack(side="left", padx=(12, 0))
        self.multi_switch = ctk.CTkSwitch(bar, text="Multi-person")
        self.multi_switch.pack(side="left", padx=(18, 0))
        self.demo_switch = ctk.CTkSwitch(bar, text="Demo timers (short)")
        self.demo_switch.pack(side="left", padx=(14, 0))
        self.mirror_switch = ctk.CTkSwitch(bar, text="Mirror view")
        self.mirror_switch.select()
        self.mirror_switch.pack(side="left", padx=(14, 0))
        self.quality_menu = ctk.CTkOptionMenu(bar, values=list(QUALITY), width=150)
        self.quality_menu.pack(side="left", padx=(14, 0))
        self.btn_calibrate = ctk.CTkButton(bar, text="Calibrate posture", width=130, state="disabled",
                                           fg_color="#555555", hover_color="#6a6a6a", command=self._calibrate)
        self.btn_calibrate.pack(side="left", padx=(14, 0))

    def _build_main(self) -> None:
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.pack(fill="both", expand=True, padx=10, pady=4)
        main.grid_columnconfigure(0, weight=1)
        main.grid_columnconfigure(1, weight=0, minsize=360)
        main.grid_rowconfigure(0, weight=1)
        self.video = VideoPanel(main)
        self.video.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        side = ctk.CTkFrame(main, corner_radius=10, width=360)
        side.grid(row=0, column=1, sticky="nsew")
        side.grid_propagate(False)
        side.grid_columnconfigure((0, 1), weight=1)
        self.lbl_status = self._card(side, 0, 0, "Detection", "Idle")
        self.lbl_fps = self._card(side, 0, 1, "FPS", "-")
        self.lbl_people = self._card(side, 1, 0, "People", "0")
        self.lbl_backend = self._card(side, 1, 1, "Backend", "-")
        ctk.CTkLabel(side, text="Current postures", anchor="w", font=ctk.CTkFont(weight="bold")).grid(
            row=2, column=0, columnspan=2, sticky="ew", padx=12, pady=(10, 0))
        self.txt_people = ctk.CTkTextbox(side, height=90, state="disabled")
        self.txt_people.grid(row=3, column=0, columnspan=2, sticky="ew", padx=10, pady=4)
        ctk.CTkLabel(side, text="Alert notifications", anchor="w", font=ctk.CTkFont(weight="bold")).grid(
            row=4, column=0, columnspan=2, sticky="ew", padx=12, pady=(6, 0))
        self.txt_alerts = ctk.CTkTextbox(side, height=170, state="disabled")
        self.txt_alerts.grid(row=5, column=0, columnspan=2, sticky="ew", padx=10, pady=4)
        ctk.CTkLabel(side, text="Session statistics", anchor="w", font=ctk.CTkFont(weight="bold")).grid(
            row=6, column=0, columnspan=2, sticky="ew", padx=12, pady=(6, 0))
        self.txt_stats = ctk.CTkTextbox(side, height=150, state="disabled")
        self.txt_stats.grid(row=7, column=0, columnspan=2, sticky="ew", padx=10, pady=(4, 10))

    def _card(self, parent, row, col, title, value):
        card = ctk.CTkFrame(parent, corner_radius=8, fg_color="#333333")
        card.grid(row=row, column=col, sticky="ew", padx=8, pady=(10 if row == 0 else 4, 0))
        ctk.CTkLabel(card, text=title, text_color="#aaaaaa", font=ctk.CTkFont(size=11)).pack(anchor="w", padx=10, pady=(6, 0))
        label = ctk.CTkLabel(card, text=value, font=ctk.CTkFont(size=14, weight="bold"), wraplength=140, justify="left")
        label.pack(anchor="w", padx=10, pady=(0, 6))
        return label

    def _build_bottom(self) -> None:
        bottom = ctk.CTkFrame(self, corner_radius=10)
        bottom.pack(fill="x", padx=10, pady=(4, 10))
        top = ctk.CTkFrame(bottom, fg_color="transparent")
        top.pack(fill="x", padx=8, pady=(6, 0))
        ctk.CTkLabel(top, text="Event history & statistics", font=ctk.CTkFont(weight="bold")).pack(side="left")
        ctk.CTkLabel(top, text="   " + DISCLAIMER, text_color="#aaaaaa").pack(side="left")
        self.scope = ctk.CTkOptionMenu(top, values=["Current/last session", "All sessions"], width=170,
                                       command=lambda _: self._refresh_tables())
        self.scope.pack(side="right")
        ctk.CTkButton(top, text="Refresh", width=80, command=self._refresh_tables).pack(side="right", padx=8)
        self.tabs = ctk.CTkTabview(bottom, height=270)
        self.tabs.pack(fill="x", padx=8, pady=(0, 8))
        for name in ("Alert history", "Posture log", "Statistics"):
            self.tabs.add(name)
        self.alert_table = AlertHistory(self.tabs.tab("Alert history"), self.db)
        self.alert_table.pack(fill="both", expand=True)
        self.posture_table = PostureLog(self.tabs.tab("Posture log"), self.db)
        self.posture_table.pack(fill="both", expand=True)
        self.stats_panel = StatisticsPanel(self.tabs.tab("Statistics"), self.db)
        self.stats_panel.pack(fill="both", expand=True)

    # ----------------------------------------------------------------- actions
    def _start_webcam(self) -> None:
        self._start(int(self.camera_index.get().split()[-1]), "webcam")

    def _open_video(self) -> None:
        path = filedialog.askopenfilename(title="Open video",
                                          filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("All files", "*.*")])
        if path:
            self._start(path, path)

    def _start(self, source, label: str) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        cfg = AppConfig.demo() if self.demo_switch.get() else AppConfig.load()
        cfg.detector.model_complexity = QUALITY[self.quality_menu.get()]
        self.worker = VideoWorker(source, label, cfg, self.db, bool(self.multi_switch.get()), self.messages,
                                  mirror=bool(self.mirror_switch.get()))
        self.lbl_status.configure(text="Starting...")
        self.video.clear("Opening source... (multi-person may download a model on first run)")
        self._set_running(True)
        self.worker.start()

    def _calibrate(self) -> None:
        """Ask the worker to measure the person's upright reference posture (sit/stand naturally for ~3 s)."""
        if self.worker is not None and self.worker.is_alive():
            self.worker.request_calibration()

    def _stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.btn_stop.configure(state="disabled")

    def _set_running(self, running: bool) -> None:
        for b in (self.btn_cam, self.btn_video):
            b.configure(state="disabled" if running else "normal")
        self.btn_stop.configure(state="normal" if running else "disabled")
        for w in (self.multi_switch, self.demo_switch, self.mirror_switch, self.quality_menu):
            w.configure(state="disabled" if running else "normal")
        self.btn_calibrate.configure(state="normal" if running else "disabled")

    # ------------------------------------------------------------------ polling
    def _poll(self) -> None:
        last_frame = None
        try:
            while True:
                kind, payload = self.messages.get_nowait()
                if kind == "frame":
                    for ev in payload.new_events:
                        if ev.kind == "start":
                            self._log_alert(ev)
                    last_frame = payload
                elif kind == "session":
                    self.session_id = payload
                elif kind == "backend":
                    self.lbl_backend.configure(text=payload.split("(")[0].strip()[:28])
                elif kind == "error":
                    messagebox.showerror("Video source error", payload)
                elif kind == "finished":
                    self._set_running(False)
                    self._set(self.lbl_status, text="Stopped")
                    self._set(self.lbl_fps, text="-")
                    self._refresh_tables()
        except queue.Empty:
            pass
        if last_frame is not None:
            self._show(last_frame)
        self.after(15, self._poll)

    def _set(self, widget, **kwargs) -> None:
        """configure() only when the value changed: every CTk configure() triggers a canvas redraw."""
        key = tuple(sorted(kwargs.items()))
        if self._cache.get(widget) != key:
            self._cache[widget] = key
            widget.configure(**kwargs)

    def _show(self, r) -> None:
        self.video.show_frame(r.frame)
        now = time.monotonic()
        self._set(self.lbl_status, text="Person detected" if r.persons else "No person detected")
        self._set(self.lbl_people, text=str(len(r.persons)))
        if now - self._last_fps_update > 0.5:                       # a readable FPS value, not a flicker
            self._last_fps_update = now
            self._set(self.lbl_fps, text=f"{r.fps:.1f}  ({r.detect_ms:.0f} ms)")
        self.video.set_alerts([f"ID {p.track_id}: {a}" for p in r.persons for a in p.alerts])
        lines = [f"ID {p.track_id}: {p.posture} ({p.confidence * 100:.0f}%)" for p in r.persons] or ["-"]
        self._set_text(self.txt_people, "\n".join(lines))
        if now - self._last_stats > 0.5:
            self._last_stats = now
            rows = [f"Session time: {fmt_seconds(r.t)}", f"Alerts so far: {r.alert_total}"]
            rows += [f"{k}: {fmt_seconds(v)}" for k, v in sorted(r.posture_seconds.items(), key=lambda kv: -kv[1])]
            self._set_text(self.txt_stats, "\n".join(rows))

    def _log_alert(self, ev) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.txt_alerts.configure(state="normal")
        self.txt_alerts.insert("1.0", f"[{stamp}] ID {ev.person_id} - {ev.alert_type.value}\n    {ev.description}\n")
        self.txt_alerts.configure(state="disabled")

    def _set_text(self, box, text: str) -> None:
        if self._cache.get(box) == text:                           # unchanged: skip the expensive rewrite
            return
        self._cache[box] = text
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("1.0", text)
        box.configure(state="disabled")

    def _refresh_tables(self) -> None:
        sid = self.session_id if self.scope.get().startswith("Current") else None
        if self.scope.get().startswith("Current") and sid is None:
            rows = self.db.get_sessions()
            sid = rows[0]["id"] if rows else None
        for panel in (self.alert_table, self.posture_table, self.stats_panel):
            panel.refresh(sid)

    def _on_close(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.worker.stop()
            self.worker.join(timeout=3)
        self.db.close()
        self.destroy()
