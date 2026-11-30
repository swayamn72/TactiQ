"""Local replay viewer for the original 3D 5v5 arena."""

import tkinter as tk
from tkinter import ttk

from arena import POSITIONS, SMOKE_POINTS, WALLS
from graybox import Point, eyes
from graybox_view import wire_box
from tactiq import EDGES, Frame


def project(point: Point) -> tuple[float, float]:
    x, y, z = point
    return 405 + 24 * x - 15 * y, 250 + 9 * x + 14 * y - 28 * z


class ArenaReplay:
    def __init__(self, root: tk.Tk, frames: list[Frame], view: str, parent=None):
        self.frames, self.tick = frames, 0
        self.root = root
        self.timer = None
        self.view = tk.StringVar(value=view)
        container = parent if parent is not None else root
        root.title("TactiQ 5v5 round review")
        controls = ttk.Frame(container, padding=10)
        controls.pack(fill="x")
        ttk.Button(controls, text="Previous", command=lambda: self.move(-1)).pack(side="left")
        ttk.Button(controls, text="Next", command=lambda: self.move(1)).pack(side="left", padx=5)
        self.play_button = ttk.Button(controls, text="Play", command=self.toggle)
        self.play_button.pack(side="left", padx=(0, 5))
        view_select = ttk.Combobox(
            controls, textvariable=self.view, values=("spectator", "attackers"), state="readonly", width=11,
        )
        view_select.pack(side="left")
        view_select.bind("<<ComboboxSelected>>", lambda event: self.draw())
        self.status = ttk.Label(controls)
        self.status.pack(side="left", padx=12)
        self.canvas = tk.Canvas(container, width=800, height=540, background="#172327", highlightthickness=0)
        self.canvas.pack()
        self.details = ttk.Label(container, padding=10, wraplength=775)
        self.details.pack(fill="x")
        root.bind("<Left>", lambda event: self.move(-1))
        root.bind("<Right>", lambda event: self.move(1))
        self.draw()

    def set_frames(self, frames: list[Frame]) -> None:
        self.pause()
        self.frames, self.tick = frames, 0
        self.draw()

    def move(self, offset: int) -> None:
        self.tick = max(0, min(len(self.frames) - 1, self.tick + offset))
        self.draw()

    def toggle(self) -> None:
        if self.timer is not None:
            self.pause()
            return
        if self.tick == len(self.frames) - 1:
            self.tick = 0
            self.draw()
        self.play_button.configure(text="Pause")
        self.timer = self.root.after(260, self.play_tick)

    def pause(self) -> None:
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.play_button.configure(text="Play")

    def play_tick(self) -> None:
        self.timer = None
        self.move(1)
        if self.tick == len(self.frames) - 1:
            self.pause()
        else:
            self.timer = self.root.after(260, self.play_tick)

    def markers(self, frame: Frame) -> dict:
        return dict(frame.visible_positions(self.view.get()))

    def draw(self) -> None:
        frame = self.frames[self.tick]
        geometry = frame.geometry
        assert geometry is not None
        self.canvas.delete("all")
        for left, right, _ in EDGES:
            self.canvas.create_line(
                *project(POSITIONS[left]), *project(POSITIONS[right]), fill="#475e64", width=5,
            )
        for label, point in POSITIONS.items():
            x, y = project(point)
            self.canvas.create_text(x, y + 14, text=label, fill="#c7d1d0")
        for wall in WALLS:
            wire_box(self.canvas, wall, project)
        if geometry.smoke_site:
            x, y = project(eyes(SMOKE_POINTS[geometry.smoke_site]))
            self.canvas.create_oval(x - 48, y - 36, x + 48, y + 36, fill="#586872", outline="#abb8bf")
        markers = self.markers(frame)
        positions = {name: project(eyes(point)) for name, point in markers.items()}
        for attacker, defender in geometry.contacts:
            if attacker in positions and defender in positions:
                self.canvas.create_line(*positions[attacker], *positions[defender], fill="#d5b47d", dash=(3, 6))
        # Group overlapping tokens so a co-located team is still legible.
        groups = {}
        for name, point in markers.items():
            groups.setdefault((point, name.startswith("A")), []).append(name)
        for (point, attacker), names in groups.items():
            x, y = project(eyes(point))
            offset = 14 if attacker else -14
            color = "#83ddbd" if attacker else "#f2a88e"
            self.canvas.create_line(*project(point), x, y, fill=color, width=2)
            self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill=color, outline="")
            self.canvas.create_text(x, y + offset, text=" ".join(names), fill=color)
        obs = frame.attackers
        time = f"Spike {obs.spike_ticks_left}" if obs.spike_ticks_left is not None else f"Clock {obs.time_left}"
        call = frame.call.value if frame.call else "setup"
        self.status.configure(text=f"Tick {obs.tick}   {time}   Call {call}   {obs.spike}")
        if self.view.get() == "spectator":
            details = " · ".join(frame.events)
        else:
            details = "Last seen: " + (", ".join(
                f"{s.player} at {s.zone} (tick {s.tick})" for s in obs.last_seen
            ) or "none")
        if frame.winner:
            details = f"{frame.winner} win by {frame.reason}. {details}"
        self.details.configure(text=details)


def show(frames: list[Frame], view: str) -> None:
    root = tk.Tk()
    ArenaReplay(root, frames, view)
    root.mainloop()
