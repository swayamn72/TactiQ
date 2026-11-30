"""Pick a call from the attacker briefing before revealing synthetic outcomes."""

import tkinter as tk
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
from tkinter import filedialog, messagebox, ttk

from arena_view import ArenaReplay
from playtest import PlaytestSession, Response
from review_scenario import PRIORS, practice_cases
from review_view import LABELS
from round_review import BRANCHES, compare, paired_p_value, review
from tactiq import Call

def briefing(obs, defenders_alive: int) -> str:
    teammates = ", ".join(f"{name} at {zone}" for name, zone in obs.teammates if zone)
    reports = "\n".join(
        f"{s.player} at {s.zone} · " + (
            "current sighting" if s.tick == obs.tick else f"{obs.tick - s.tick} ticks ago"
        )
        for s in obs.last_seen
    )
    return (
        f"{obs.time_left} ticks until the plant deadline\n"
        f"{defenders_alive} defenders alive\n"
        f"Spike {obs.spike} · {obs.smoke_charges} smoke charges\n\n"
        f"Attackers\n{teammates}\n\n"
        f"Enemy sightings\n{reports or 'No sightings available.'}\n"
        f"Sites checked now · {', '.join(obs.visible_sites) or 'none'}"
    )


def replay_feedback(frames) -> str:
    start = frames[0].attackers
    finish = frames[-1]
    seen = next(
        ((frame.attackers.tick, s) for frame in frames[1:] for s in frame.attackers.last_seen
         if s.tick == frame.attackers.tick),
        None,
    )
    plant = next((frame.attackers.tick for frame in frames if frame.attackers.spike_ticks_left is not None), None)
    commits = {Call.A: "A", Call.B: "B", Call.SMOKE_A: "A", Call.SMOKE_B: "B"}
    committed = next((frame for frame in frames if frame.call in commits), None)
    notes = []
    if seen:
        tick, report = seen
        timing = "1 tick" if tick - start.tick == 1 else f"{tick - start.tick} ticks"
        notes.append(f"First new sighting came after {timing}. {report.player} was at {report.zone}.")
    else:
        notes.append("The team received no new enemy sightings.")
    if committed:
        remaining = max(0, start.time_left - (committed.attackers.tick - start.tick - 1))
        notes.append(f"The team committed to {commits[committed.call]} with {remaining} ticks left.")
    if plant is not None:
        elapsed = plant - start.tick
        notes.append(f"The Spike was planted after {elapsed} {'tick' if elapsed == 1 else 'ticks'}.")
    else:
        notes.append(f"The round ended without a plant. {finish.reason.capitalize()}.")
    return " ".join(notes)


def ranking_feedback(profiles, selected: str) -> str:
    leaders = []
    for prior, results in profiles.items():
        best = max(result.wins for result in results.values())
        top = tuple(call for call, result in results.items() if result.wins == best)
        leaders.append((prior, top))
    if all(top == leaders[0][1] for _, top in leaders):
        names = ", ".join(LABELS[call] for call in leaders[0][1])
        verb = "led" if len(leaders[0][1]) == 1 else "tied for first"
        comparison = f"{names} {verb} in the samples for all assumptions."
    else:
        comparison = "The highest sampled win rate changed across defender assumptions."
    matches = sum(selected in top for _, top in leaders)
    comparisons = sum(len(results) - 1 for results in profiles.values())
    clear = [
        prior for prior, results in profiles.items()
        if any(
            call != selected and result.won_only > result.lost_only
            and paired_p_value(result.won_only, result.lost_only) < 0.05 / comparisons
            for call, result in results.items()
        )
    ]
    evidence = (
        f"Another call clearly beat yours under {', '.join(clear)} in this simulation."
        if clear else "These samples do not show a clear alternative over your call."
    )
    return f"{comparison} Your call led or tied in {matches} of {len(leaders)}. {evidence}"


class PracticeWindow:
    def __init__(self, root, seed, rounds, arena, playtest=False):
        self.root, self.seed, self.rounds, self.arena = root, seed, rounds, arena
        self.cases = practice_cases()
        self.case_name = tk.StringVar(value=self.cases[0].title)
        self.choice = tk.StringVar()
        self.request = 0
        self.replay = None
        self.session = PlaytestSession(seed, rounds, arena.contact_probability, arena.holding_advantage) if playtest else None
        self.exported_count = 0
        self.reason_before = tk.StringVar()
        controls = ttk.Frame(root, padding=12)
        controls.pack(fill="x")
        ttk.Label(controls, text="Situation").pack(side="left")
        self.selector = ttk.Combobox(
            controls, textvariable=self.case_name, values=tuple(case.title for case in self.cases),
            state="readonly", width=34,
        )
        self.selector.pack(side="left", padx=8)
        self.selector.bind("<<ComboboxSelected>>", self.reset)
        if self.session is not None:
            self.progress = ttk.Label(controls)
            self.progress.pack(side="left", padx=8)
            self.export_button = ttk.Button(controls, text="Export responses", command=self.export_responses)
            self.export_button.pack(side="left")
            self.update_progress()
            root.protocol("WM_DELETE_WINDOW", self.close_playtest)
        self.body = ttk.Frame(root, padding=12)
        self.body.pack(fill="both", expand=True)
        self.reset()

    def current_case(self):
        return next(case for case in self.cases if case.title == self.case_name.get())

    def clear_body(self):
        if self.replay is not None:
            self.replay.pause()
            self.replay = None
            self.root.unbind("<Left>")
            self.root.unbind("<Right>")
        for widget in self.body.winfo_children():
            widget.destroy()

    def reset(self, event=None):
        self.request += 1
        self.clear_body()
        self.root.title("TactiQ decision practice")
        self.choice.set("")
        self.reason_before.set("")
        case = self.current_case()
        obs = case.start(self.seed, self.arena).observe()
        ttk.Label(self.body, text=briefing(obs, case.defenders_alive), wraplength=520).pack(anchor="w")
        if self.session is not None and case.title in self.session.responses:
            ttk.Label(self.body, text="Response saved. Choose another situation or export your responses.").pack(anchor="w", pady=12)
            return
        ttk.Label(self.body, text="What would you call?").pack(anchor="w", pady=(14, 4))
        submit = ttk.Button(self.body, text="Review my call", command=self.submit, state="disabled")
        for name, label in LABELS.items():
            ttk.Radiobutton(
                self.body, text=label, value=name, variable=self.choice,
                command=lambda: submit.state(("!disabled",)),
            ).pack(anchor="w", pady=2)
        if self.session is not None:
            ttk.Label(self.body, text="Why would you make that call?").pack(anchor="w", pady=(12, 3))
            ttk.Entry(self.body, textvariable=self.reason_before, width=65).pack(anchor="w")
            ttk.Label(self.body, text="Leave names and account handles out of your responses.").pack(anchor="w")
        submit.pack(anchor="w", pady=12)

    def submit(self):
        selected = self.choice.get()
        case = self.current_case()
        if selected not in BRANCHES or self.replay is not None or (
            self.session is not None and case.title in self.session.responses
        ):
            return
        initial_reason = self.reason_before.get().strip()
        if self.session is not None and not initial_reason:
            messagebox.showinfo("Before the replay", "Write why you chose this call.", parent=self.root)
            return
        if self.session is not None:
            self.selector.configure(state="disabled")
        self.clear_body()
        request = self.request
        frames = review(case.start(self.seed, self.arena), BRANCHES[selected])
        panel = ttk.Frame(self.body)
        panel.pack(side="left")
        self.replay = ArenaReplay(self.root, frames, "attackers", panel)
        self.root.title("TactiQ decision practice")
        feedback = ttk.Frame(self.body, padding=(12, 0))
        feedback.pack(side="left", fill="y")
        ttk.Label(feedback, text=f"Your call · {LABELS[selected]}", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        if case.recorded_call:
            ttk.Label(feedback, text=f"Recorded call · {LABELS[case.recorded_call]}").pack(anchor="w", pady=(4, 0))
        if case.recorded_outcome:
            ttk.Label(feedback, text=f"Recorded outcome · {case.recorded_outcome}").pack(anchor="w")
        ttk.Label(feedback, text=replay_feedback(frames), wraplength=320).pack(anchor="w", pady=8)
        self.status = ttk.Label(feedback, text="Comparing synthetic rounds…", wraplength=320)
        self.status.pack(anchor="w")
        self.results = ttk.Treeview(feedback, columns=PRIORS, height=len(BRANCHES))
        self.results.heading("#0", text="Call")
        self.results.column("#0", width=130, stretch=False)
        for prior in PRIORS:
            self.results.heading(prior, text=prior)
            self.results.column(prior, width=63, anchor="e", stretch=False)
        self.results.pack(anchor="w", pady=8)
        if self.session is not None:
            self.respond_button = ttk.Button(
                feedback, text="Record my response", state="disabled",
                command=lambda: self.collect_response(case.title, selected, initial_reason),
            )
            self.respond_button.pack(anchor="w")
        queue = SimpleQueue()

        def calculate():
            try:
                queue.put({prior: compare(case, self.arena, self.seed, self.rounds, prior, selected) for prior in PRIORS})
            except Exception as error:
                queue.put(error)

        def poll():
            if request != self.request:
                return
            try:
                profiles = queue.get_nowait()
            except Empty:
                self.root.after(70, poll)
                return
            if isinstance(profiles, Exception):
                self.status.configure(text=f"Comparison failed: {profiles}")
                if self.session is not None:
                    self.selector.configure(state="readonly")
                return
            for branch, label in LABELS.items():
                self.results.insert("", "end", text=label, values=tuple(
                    f"{profiles[prior][branch].wins / self.rounds:.1%}" for prior in PRIORS
                ))
            self.status.configure(text=f"{self.rounds} synthetic rounds per call and assumption. "
                                       + ranking_feedback(profiles, selected))
            if self.session is not None:
                self.respond_button.state(("!disabled",))

        Thread(target=calculate, daemon=True).start()
        self.root.after(70, poll)

    def update_progress(self):
        count = len(self.session.responses)
        self.progress.configure(text=f"{count}/{len(self.cases)} responses")
        self.export_button.state(("!disabled",) if count else ("disabled",))

    def export_responses(self):
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Save local playtest responses", defaultextension=".json",
            initialfile=f"tactiq-playtest-{self.session.session_id[:8]}.json",
            filetypes=(("JSON files", "*.json"),),
        )
        if path:
            try:
                Path(path).write_text(self.session.export(), encoding="utf-8")
                self.exported_count = len(self.session.responses)
            except OSError as error:
                messagebox.showerror("Export failed", str(error), parent=self.root)

    def close_playtest(self):
        if len(self.session.responses) > self.exported_count and not messagebox.askyesno(
            "Close playtest", "Close without exporting the latest responses?", parent=self.root,
        ):
            return
        self.root.destroy()

    def collect_response(self, scenario, selected, initial_reason):
        dialog = tk.Toplevel(self.root)
        dialog.title("After reviewing your call")
        dialog.transient(self.root)
        dialog.grab_set()
        form = ttk.Frame(dialog, padding=14)
        form.pack(fill="both", expand=True)
        after = tk.StringVar()
        reason = tk.StringVar()
        friction = tk.StringVar()
        ttk.Label(form, text="What would you call now?").pack(anchor="w")
        ttk.Combobox(form, textvariable=after, values=tuple(LABELS.values()), state="readonly").pack(fill="x")
        ttk.Label(form, text="Why would you keep or change the call?").pack(anchor="w", pady=(8, 2))
        ttk.Entry(form, textvariable=reason, width=64).pack(fill="x")
        ttk.Label(form, text="What felt unclear or unrealistic? (optional)").pack(anchor="w", pady=(8, 2))
        ttk.Entry(form, textvariable=friction, width=64).pack(fill="x")
        feedback = ttk.Label(form)
        feedback.pack(anchor="w")

        def save():
            call = next((key for key, label in LABELS.items() if after.get() == label), "")
            try:
                self.session.add(Response(scenario, selected, initial_reason, call, reason.get().strip(),
                                          friction.get().strip()))
            except ValueError:
                feedback.configure(text="Choose a call and explain why before saving.")
                return
            self.update_progress()
            self.respond_button.configure(text="Response saved", state="disabled")
            self.selector.configure(state="readonly")
            dialog.destroy()

        ttk.Button(form, text="Save response", command=save).pack(anchor="w", pady=(8, 0))


def show_practice(seed, rounds, arena, playtest=False):
    root = tk.Tk()
    PracticeWindow(root, seed, rounds, arena, playtest)
    root.mainloop()
