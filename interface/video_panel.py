"""Live video preview with an alert banner.

The picture is shown in a plain tkinter Label with an ImageTk.PhotoImage.  (Creating a new
CTkImage for every frame made CustomTkinter free the previous image while the label still
referenced it -> "image pyimageNNN doesn't exist".)  The new PhotoImage is assigned to the
label BEFORE the old one is released, so the label never points at a dead image.
"""
import tkinter as tk

import customtkinter as ctk
import cv2
from PIL import Image, ImageTk


class VideoPanel(ctk.CTkFrame):
    def __init__(self, master):
        super().__init__(master, corner_radius=10)
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.banner = ctk.CTkLabel(self, text="No active alerts", height=34, corner_radius=8,
                                   fg_color="#1f6f3a", font=ctk.CTkFont(size=14, weight="bold"))
        self.banner.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 4))
        self.view = tk.Label(self, text="Start the webcam or open a video file", bg="#111111",
                             fg="#aaaaaa", font=("Segoe UI", 12), borderwidth=0, highlightthickness=0)
        self.view.grid(row=1, column=0, sticky="nsew", padx=8, pady=(4, 8))
        self._photo = None            # strong reference to the image currently displayed
        self._banner_state = None

    def show_frame(self, frame_bgr) -> None:
        avail_w = max(self.view.winfo_width() - 4, 160)
        avail_h = max(self.view.winfo_height() - 4, 120)
        h, w = frame_bgr.shape[:2]
        scale = min(avail_w / w, avail_h / h)
        size = (max(int(w * scale), 1), max(int(h * scale), 1))
        if size != (w, h):                # only resize when the panel size differs from the frame
            frame_bgr = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.view)
        self.view.configure(image=photo, text="")
        self._photo = photo           # old image is released only after the label uses the new one

    def clear(self, message: str) -> None:
        self.view.configure(image="", text=message)
        self._photo = None

    def set_alerts(self, texts) -> None:
        state = tuple(texts)
        if state == self._banner_state:   # unchanged -> no redraw
            return
        self._banner_state = state
        if texts:
            self.banner.configure(text="WARNING: " + "  |  ".join(texts)[:150], fg_color="#b3261e")
        else:
            self.banner.configure(text="No active alerts", fg_color="#1f6f3a")
