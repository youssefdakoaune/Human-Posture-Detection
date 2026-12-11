"""Event history tables and Matplotlib statistics (read from SQLite)."""
import time
import tkinter as tk
from tkinter import ttk

import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from database.database_manager import DatabaseManager

BG, FG = "#2b2b2b", "#dddddd"


def style_treeview() -> None:
    style = ttk.Style()
    style.theme_use("clam")
    style.configure("Treeview", background=BG, fieldbackground=BG, foreground=FG, rowheight=24, borderwidth=0)
    style.configure("Treeview.Heading", background="#3a3a3a", foreground=FG, relief="flat")
    style.map("Treeview", background=[("selected", "#1f538d")])


def fmt_time(ts) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)) if ts else ""


class TablePanel(ctk.CTkFrame):
    """Generic table: `fetch(session_id)` returns rows, `render(row)` turns a row into a tuple."""

    def __init__(self, master, columns, widths, fetch, render):
        super().__init__(master, fg_color="transparent")
        self.fetch, self.render = fetch, render
        self.tree = ttk.Treeview(self, columns=columns, show="headings", height=7)
        for col, width in zip(columns, widths):
            self.tree.heading(col, text=col)
            self.tree.column(col, width=width, anchor="w")
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    def refresh(self, session_id) -> None:
        self.tree.delete(*self.tree.get_children())
        for row in self.fetch(session_id):
            self.tree.insert("", "end", values=self.render(row))


class AlertHistory(TablePanel):
    def __init__(self, master, db: DatabaseManager):
        super().__init__(
            master, ("Time", "Session", "Person", "Alert", "Severity", "Duration (s)", "Description"),
            (150, 60, 60, 170, 70, 85, 520), db.get_alerts,
            lambda r: (fmt_time(r["timestamp"]), r["session_id"], f"ID {r['person_id']}", r["alert_type"],
                       r["severity"], "" if r["duration_s"] is None else f"{r['duration_s']:.1f}", r["description"]))


class PostureLog(TablePanel):
    def __init__(self, master, db: DatabaseManager):
        super().__init__(
            master, ("Start", "Session", "Person", "Posture", "Duration (s)"), (170, 70, 80, 180, 110),
            db.get_posture_segments,
            lambda r: (fmt_time(r["start_ts"]), r["session_id"], f"ID {r['person_id']}", r["posture"],
                       f"{r['duration_s']:.1f}"))


class StatisticsPanel(ctk.CTkFrame):
    """Bar charts: time spent per posture and number of abnormal events per type."""

    def __init__(self, master, db: DatabaseManager):
        super().__init__(master, fg_color="transparent")
        self.db = db
        self.figure = Figure(figsize=(9, 2.6), facecolor=BG)
        self.ax_posture = self.figure.add_subplot(1, 2, 1)
        self.ax_alerts = self.figure.add_subplot(1, 2, 2)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _style(self, ax, title, ylabel):
        ax.set_facecolor(BG)
        ax.set_title(title, color=FG, fontsize=10)
        ax.set_ylabel(ylabel, color=FG, fontsize=9)
        ax.tick_params(colors=FG, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#666666")

    def refresh(self, session_id) -> None:
        durations = self.db.get_posture_durations(session_id)
        counts = self.db.get_alert_counts(session_id)
        self.ax_posture.clear(); self.ax_alerts.clear()
        self._style(self.ax_posture, "Time per posture", "seconds")
        self._style(self.ax_alerts, "Abnormal events", "count")
        if durations:
            self.ax_posture.bar(list(durations), list(durations.values()), color="#4c9be8")
        else:
            self.ax_posture.text(0.5, 0.5, "no data yet", color=FG, ha="center", transform=self.ax_posture.transAxes)
        if counts:
            self.ax_alerts.bar(list(counts), list(counts.values()), color="#e8654c")
            self.ax_alerts.yaxis.get_major_locator().set_params(integer=True)
        else:
            self.ax_alerts.text(0.5, 0.5, "no events", color=FG, ha="center", transform=self.ax_alerts.transAxes)
        for ax in (self.ax_posture, self.ax_alerts):
            for label in ax.get_xticklabels():
                label.set_rotation(20); label.set_ha("right")
        self.figure.tight_layout()
        self.canvas.draw_idle()
