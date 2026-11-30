"""Interactive call comparison and 3D replay for a synthetic scenario."""

import tkinter as tk
from queue import Empty, SimpleQueue
from threading import Thread
from tkinter import ttk

from arena import Arena
from arena_view import ArenaReplay
from round_review import BRANCHES, CASES, compare, review
from review_scenario import PRIORS, AnnotatedCase

LABELS = {
    "commit-a": "Commit A",
    "commit-b": "Commit B",
    "hold": "Hold, then decide",
    "scout-a": "Scout A, then decide",
    "scout-b": "Scout B, then decide",
}


class ReviewWindow:
    def __init__(
        self, root: tk.Tk, case: str, seed: int, rounds: int, view: str,
        cases=None, prior: str = "uniform", arena: Arena | None = None,
    ):
        self.root, self.seed, self.rounds = root, seed, rounds
        self.arena = arena or Arena()
        self.cases = CASES if cases is None else cases
        self.case = tk.StringVar(value=case)
        self.prior = tk.StringVar(value=prior)
        self.branch = tk.StringVar(value=LABELS[self.recorded_call(case)])
        body = ttk.Frame(root)
        body.pack(fill="both", expand=True)
        replay_panel = ttk.Frame(body)
        replay_panel.pack(side="left", fill="both", expand=True)
        sidebar = ttk.Frame(body, padding=14)
        sidebar.pack(side="right", fill="y")
        self.replay = ArenaReplay(root, self.frames(), view, replay_panel)
        ttk.Label(sidebar, text="Synthetic round comparison", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        ttk.Label(sidebar, text="Situation").pack(anchor="w", pady=(12, 2))
        selector = ttk.Combobox(sidebar, textvariable=self.case, values=tuple(self.cases), state="readonly")
        selector.pack(fill="x")
        selector.bind("<<ComboboxSelected>>", self.select_case)
        ttk.Label(sidebar, text="Hidden defender assumption").pack(anchor="w", pady=(12, 2))
        priors = ttk.Combobox(sidebar, textvariable=self.prior, values=PRIORS, state="readonly")
        priors.pack(fill="x")
        priors.bind("<<ComboboxSelected>>", self.change_case)
        ttk.Label(sidebar, text="Replay call").pack(anchor="w", pady=(12, 2))
        branches = ttk.Combobox(sidebar, textvariable=self.branch, values=tuple(LABELS.values()), state="readonly")
        branches.pack(fill="x")
        branches.bind("<<ComboboxSelected>>", self.change_case)
        self.compare_button = ttk.Button(sidebar, text="Compare calls", command=self.run_comparison)
        self.compare_button.pack(fill="x", pady=12)
        self.results = ttk.Treeview(sidebar, columns=("wins", "plants", "delta"), height=5)
        self.results.heading("#0", text="Call")
        self.results.heading("wins", text="Win rate")
        self.results.heading("plants", text="Plants")
        self.results.heading("delta", text="vs call")
        self.results.column("#0", width=145, stretch=False)
        self.results.column("wins", width=65, anchor="e", stretch=False)
        self.results.column("plants", width=53, anchor="e", stretch=False)
        self.results.column("delta", width=58, anchor="e", stretch=False)
        self.results.pack(fill="x")
        self.summary = ttk.Label(sidebar, wraplength=260)
        self.summary.pack(anchor="w", pady=12)
        self.annotation = ttk.Label(sidebar, wraplength=260)
        self.annotation.pack(anchor="w")
        self.change_case()

    def selected_call(self) -> str:
        return next(key for key, label in LABELS.items() if label == self.branch.get())

    def recorded_call(self, name: str) -> str:
        case = self.cases[name]
        return (case.recorded_call or "commit-a") if isinstance(case, AnnotatedCase) else "commit-a"

    def select_case(self, event=None) -> None:
        self.branch.set(LABELS[self.recorded_call(self.case.get())])
        self.change_case()

    def frames(self):
        action = self.selected_call()
        case = self.cases[self.case.get()]
        return review(case.start(self.seed, self.arena, self.prior.get()), BRANCHES[action])

    def change_case(self, event=None) -> None:
        case = self.cases[self.case.get()]
        self.results.delete(*self.results.get_children())
        self.summary.configure(text=f"{case.start_zone}, {case.time_left} ticks left. Replay seed {self.seed}.")
        notes = []
        if isinstance(case, AnnotatedCase):
            if case.source_note:
                notes.append(case.source_note)
            if case.recorded_outcome:
                notes.append(f"Recorded outcome {case.recorded_outcome}.")
        self.annotation.configure(text="\n".join(notes))
        self.replay.set_frames(self.frames())

    def run_comparison(self) -> None:
        if self.compare_button.instate(("disabled",)):
            return
        request = self.case.get(), self.prior.get(), self.selected_call()
        case, prior, reference = request
        result_queue = SimpleQueue()
        self.compare_button.state(("disabled",))
        self.summary.configure(text=f"Simulating {self.rounds} rounds per call…")

        def calculate() -> None:
            try:
                result_queue.put(compare(self.cases[case], self.arena, self.seed, self.rounds, prior, reference))
            except Exception as error:
                result_queue.put(error)

        def poll() -> None:
            try:
                results = result_queue.get_nowait()
            except Empty:
                self.root.after(70, poll)
                return
            self.compare_button.state(("!disabled",))
            if request != (self.case.get(), self.prior.get(), self.selected_call()):
                return
            if isinstance(results, Exception):
                self.summary.configure(text=f"Comparison failed: {results}")
                return
            self.display_results(results)

        Thread(target=calculate, daemon=True).start()
        self.root.after(70, poll)

    def display_results(self, results) -> None:
        self.results.delete(*self.results.get_children())
        for name, item in results.items():
            delta = 100 * (item.won_only - item.lost_only) / self.rounds
            self.results.insert("", "end", text=LABELS[name], values=(
                f"{item.wins / self.rounds:.1%}", f"{item.plants}/{self.rounds}", f"{delta:+.1f} pp",
            ))
        self.summary.configure(text=f"{self.rounds} matched synthetic rounds per call. "
                               f"Compared with {self.branch.get()}. Replay seed {self.seed}.")


def show_review(
    case: str, seed: int, rounds: int, view: str,
    cases=None, prior: str = "uniform", arena: Arena | None = None,
) -> None:
    root = tk.Tk()
    ReviewWindow(root, case, seed, rounds, view, cases, prior, arena)
    root.mainloop()
