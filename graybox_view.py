"""Local orthographic replay viewer for the headless graybox."""

import tkinter as tk
from itertools import product
from tkinter import ttk

from graybox import FAR_PLATFORM, ROUTE, SECTIONS, Box, Point, eyes, replay


def project(point: Point) -> tuple[float, float]:
    x, y, z = point
    return 335 + 34 * x - 22 * y, 260 + 11 * x + 17 * y - 32 * z


def polygon(canvas: tk.Canvas, points, **style) -> None:
    canvas.create_polygon([project(point) for point in points], **style)


def wire_box(canvas: tk.Canvas, box: Box, projector=project) -> None:
    for axis in range(3):
        for sides in product((False, True), repeat=2):
            coordinates = iter(sides)
            start = tuple(
                box.low[i] if i == axis else (box.high[i] if next(coordinates) else box.low[i])
                for i in range(3)
            )
            end = tuple(box.high[i] if i == axis else start[i] for i in range(3))
            canvas.create_line(*projector(start), *projector(end), fill="#c99878", width=2)


class ReplayWindow:
    def __init__(self, root: tk.Tk, start: str):
        self.root = root
        root.title("TactiQ 3D sightline replay")
        self.case = tk.StringVar(value=start)
        self.tick = 0
        self.frames = replay(SECTIONS[start])
        controls = ttk.Frame(root, padding=10)
        controls.pack(fill="x")
        choices = ttk.Combobox(
            controls, textvariable=self.case, values=tuple(SECTIONS), state="readonly",
            width=8,
        )
        choices.pack(side="left")
        choices.bind("<<ComboboxSelected>>", self.change_case)
        ttk.Button(controls, text="Previous", command=lambda: self.move(-1)).pack(side="left", padx=5)
        ttk.Button(controls, text="Next", command=lambda: self.move(1)).pack(side="left")
        self.status = ttk.Label(controls)
        self.status.pack(side="left", padx=15)
        self.canvas = tk.Canvas(root, width=800, height=500, background="#172327", highlightthickness=0)
        self.canvas.pack()
        root.bind("<Left>", lambda event: self.move(-1))
        root.bind("<Right>", lambda event: self.move(1))
        self.draw()

    def change_case(self, event) -> None:
        self.frames = replay(SECTIONS[self.case.get()])
        self.draw()

    def move(self, offset: int) -> None:
        self.tick = max(0, min(len(self.frames) - 1, self.tick + offset))
        self.draw()

    def draw(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        frame = self.frames[self.tick]
        section = SECTIONS[self.case.get()]
        last = "none" if frame.last_seen is None else f"tick {frame.last_seen}"
        self.status.configure(text=f"Tick {frame.tick:02}   Sightline {frame.occlusion}   Last seen {last}")
        for start, end in zip(ROUTE, ROUTE[1:]):
            polygon(canvas, (
                (start[0], start[1] - 0.7, start[2]), (end[0], end[1] - 0.7, end[2]),
                (end[0], end[1] + 0.7, end[2]), (start[0], start[1] + 0.7, start[2]),
            ), fill="#334a50", outline="#637c80")
        polygon(canvas, ((8, -2, 0), (12, -2, 0), (12, 2, 0), (8, 2, 0)),
                fill="#334a50", outline="#637c80")
        for wall in section.walls:
            wire_box(canvas, wall)
        for smoke in section.smokes:
            if smoke.starts <= frame.tick < smoke.expires:
                x, y = project(smoke.center)
                canvas.create_oval(x - 43, y - 34, x + 43, y + 34, fill="#52626b", outline="#8a9ba3")
        scout_eye, far_eye = project(eyes(frame.scout)), project(eyes(FAR_PLATFORM))
        color = "#7de0be" if frame.occlusion == "clear" else "#e5a68b"
        canvas.create_line(*scout_eye, *far_eye, fill=color, dash=(5, 5), width=2)
        for feet, label, tint in (
            (frame.scout, "Scout", "#7de0be"), (FAR_PLATFORM, "Far platform", "#f7bb93"),
        ):
            x, y = project(eyes(feet))
            canvas.create_line(*project(feet), x, y, fill=tint, width=3)
            canvas.create_oval(x - 5, y - 5, x + 5, y + 5, fill=tint, outline="")
            canvas.create_text(x, y - 14, text=label, fill=tint)


def show(start: str) -> None:
    root = tk.Tk()
    ReplayWindow(root, start)
    root.mainloop()
