"""Desktop spectator for Regent's local strategy simulator."""

import argparse
from dataclasses import asdict
import json
import math
from uuid import uuid4

from autoplay import SESSIONS
from evaluation.benchmark_runner import TRAINING, Turn, episode_turns
from learning.hybrid_agent import Policy, StrategyPolicy
from schema.game_state import MarchStatus, TileType
from simulator.engine import SimActionType
from self_play import SelfPlay, learned_model, play_goal, position


LIVE_MEMORY = SESSIONS / "companion-economic-effects-v2.json"


def action_receipt(turn: Turn) -> dict:
    """Compare an action-specific effect against waiting from the identical simulator state."""
    action = turn.action
    receipt = {
        "actor": "Regent hybrid policy", "decision": turn.choice, "command": action.action_type.value,
        "march": action.march_id, "target": [action.target_x, action.target_y],
        "accepted": turn.outcome["success"], "tick": turn.tick,
        "reason": turn.outcome.get("blocked_reason") or turn.outcome.get("failure_reason"),
    }
    if "blocked_reason" in turn.outcome:
        return dict(receipt, verdict="Blocked")
    if not receipt["accepted"]:
        return dict(receipt, verdict="Rejected")
    if action.action_type == SimActionType.NOOP:
        return dict(receipt, verdict="Wait")
    if turn.if_waited is None:
        return dict(receipt, verdict="Accepted")

    states = (turn.before, turn.after, turn.if_waited)
    if action.march_id is not None:
        marches = [next(m for m in state.marches if m.march_id == action.march_id) for state in states]
        field = f"March {action.march_id} order"
        values = [(m.status.value, m.target_x, m.target_y) for m in marches]
    elif action.action_type == SimActionType.TRAIN_TROOPS:
        field = "Troops trained"
        values = [turn.recruits_before, turn.recruits_after, turn.recruits_if_waited]
    elif action.action_type == SimActionType.UPGRADE_BUILDING:
        field = "City level / queue seconds"
        values = [(state.city_level, state.city_queue_remaining_sec) for state in states]
    elif action.action_type == SimActionType.RESEARCH:
        field = "Research level / queue seconds"
        values = [(state.research_level, state.city_queue_remaining_sec) for state in states]
    else:
        return dict(receipt, verdict="Accepted")
    before, actual, waited = values
    return dict(receipt, verdict="Verified" if actual != waited else "Accepted",
                field=field, before=before, actual=actual, if_waited=waited)


TILES = {
    TileType.EMPTY: ("", "#edf1e8"), TileType.PLAYER_CITY: ("City", "#a4c6ce"),
    TileType.RESOURCE_FOOD: ("Food", "#e9d798"), TileType.RESOURCE_WOOD: ("Wood", "#acd4ad"),
    TileType.RESOURCE_STONE: ("Stone", "#c9cbd4"), TileType.RESOURCE_GOLD: ("Gold", "#ecc580"),
    TileType.BARBARIAN_CAMP: ("Camp", "#e4b3aa"), TileType.ALLIANCE_PASS: ("Pass", "#d1c4d8"),
}


def march_timer(march, turn):
    if march.status in (MarchStatus.MOVING_TO_TARGET, MarchStatus.RETURNING) and march.target_x is not None:
        distance = math.hypot(march.current_x - march.target_x, march.current_y - march.target_y)
        return f"{math.ceil(distance / march.speed)}s travel"
    if march.status == MarchStatus.GATHERING and turn.gathering_rate > 0:
        tile = turn.after.tiles.get(f"{int(march.current_x)}_{int(march.current_y)}")
        if tile and tile.remaining_resources is not None:
            units = min(march.load_capacity - march.current_load, tile.remaining_resources)
            return f"~{math.ceil(units / turn.gathering_rate)}s gather"
    return "—"


class Companion:
    def __init__(self, root, episodes, seed, folder, *, scripted=False):
        import tkinter as tk
        from tkinter import ttk
        self.root, self.episodes, self.seed = root, episodes, seed
        self.director = None if scripted else SelfPlay(learned_model(LIVE_MEMORY), seed)
        self.agent = StrategyPolicy(Policy.HYBRID, seed, game="regent-sandbox", version="0.1") if scripted else None
        self.log = (folder / "events.jsonl").open("x", encoding="utf-8", buffering=1)
        self.number = self.met = self.verified = self.decisions = 0
        self.turns = self.timer = None
        self.finished = False
        self.running = True
        root.title("Regent Companion • Local simulator")
        root.geometry("1040x640")
        root.minsize(790, 530)
        frame = ttk.Frame(root, padding=16)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=2)
        frame.columnconfigure(1, weight=3)
        frame.rowconfigure(2, weight=1)
        frame.rowconfigure(4, weight=1)
        self.heading = ttk.Label(frame, text="Local strategy simulator", font=("Segoe UI", 18, "bold"))
        self.heading.grid(row=0, column=0, columnspan=2, sticky="w")
        self.status = ttk.Label(frame)
        self.status.grid(row=1, column=0, columnspan=2, sticky="w", pady=(3, 10))
        self.map = tk.Canvas(frame, width=275, height=265, bg="#f6f7f1", highlightthickness=0)
        self.map.grid(row=2, column=0, sticky="nsew", padx=(0, 10))
        self.table = ttk.Treeview(frame, columns=("march","commander","troops","task","load","eta"), show="headings", height=5)
        for col, label, width in zip(self.table["columns"], ("March","Commander","Troops","Activity","Cargo","Timer"), (42,75,115,115,50,92)):
            self.table.heading(col, text=label)
            self.table.column(col, width=width, minwidth=34)
        self.table.grid(row=2, column=1, sticky="nsew")
        ttk.Label(frame, text="Agent decisions", font=("Segoe UI", 12, "bold")).grid(row=3, column=0, sticky="w", pady=(10, 5))
        self.history = tk.Text(frame, height=6, wrap="word", font=("Consolas", 10), padx=8, pady=6, state="disabled")
        self.history.grid(row=4, column=0, columnspan=2, sticky="nsew")
        controls = ttk.Frame(frame)
        controls.grid(row=5, column=0, columnspan=2, sticky="w", pady=(10, 0))
        self.pause = ttk.Button(controls, text="Pause", command=self.toggle)
        self.pause.pack(side="left")
        self.step = ttk.Button(controls, text="Step", command=self.single_step)
        self.step.pack(side="left", padx=5)
        self.turn = None
        self.map.bind("<Configure>", lambda _: self.draw_map() if self.turn else None)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.timer = root.after(400, self.advance)

    def record(self, event, **fields):
        self.log.write(json.dumps(dict(event=event, episode=self.number, **fields)) + "\n")

    def line(self, text):
        self.history.configure(state="normal")
        self.history.insert("end", text + "\n")
        self.history.see("end")
        self.history.configure(state="disabled")

    def draw_map(self):
        canvas, state = self.map, self.turn.after
        canvas.delete("all")
        radius = max(abs(t.x) for t in state.tiles.values())
        size = min(canvas.winfo_width(), canvas.winfo_height()) / (2 * radius + 1)
        left = (canvas.winfo_width() - size * (2 * radius + 1)) / 2
        for tile in state.tiles.values():
            x, y = left + (radius + tile.x) * size, (radius - tile.y) * size
            name, color = TILES[tile.tile_type]
            canvas.create_rectangle(x, y, x+size, y+size, fill=color, outline="#ffffff")
            canvas.create_text(x+size/2, y+size*.26, text=name, fill="#263c37")
        positions = {}
        for march in state.marches:
            positions.setdefault((march.current_x, march.current_y), []).append(str(march.march_id))
        for (mx, my), ids in positions.items():
            x, y = left + (radius+mx+.5)*size, (radius-my+.68)*size
            canvas.create_text(x, y, text="·".join(ids), fill="#124993", font=("Segoe UI", 10, "bold"))

    def learn_effect(self, before, name, after, waited):
        self.director.model = learned_model(LIVE_MEMORY, experience=(before, name, after, waited))
        self.record("observed_effect", command=name, before=before._asdict(), after=after._asdict(),
                    if_waited=waited._asdict(), score_gain_over_wait=round(after.value() - waited.value(), 3))

    def start_goal(self):
        self.number += 1
        if self.director is not None:
            sim = self.director.sim
            state = position(sim)
            goal, action = self.director.select()
            self.turns = play_goal(sim, goal, action, observe=self.learn_effect, compare_wait=True)
            self.heading.configure(text=f"Regent chose to {goal.description.lower()}")
            self.record("goal_selected", state=state._asdict(), **asdict(goal))
            self.line(f"Goal {self.number}: {goal.description}. Food {state.food:,}, wood {state.wood:,}, "
                      f"city level {state.city}, trained troops {state.recruits:,}.")
            self.line(f"Based on {goal.trials} trials. Expected gains over two decisions: " +
                      ", ".join(f"{key} {v:+.2f}" for key, v in sorted(goal.scores.items(), key=lambda pair: -pair[1])))
            return
        scenario = TRAINING[self.number % len(TRAINING)]
        episode_seed = self.seed + self.number - 1
        self.turns = episode_turns(self.agent, scenario, episode_seed, training=True, compare_wait=True)
        self.heading.configure(text=f"{scenario.name.title()}  ·  Local simulator")
        self.record("episode_started", scenario=scenario.name, seed=episode_seed)
        self.line(f"Episode {self.number}   {scenario.name.title()}")

    def advance(self):
        self.timer = None
        if self.turns is None:
            self.start_goal()
        try:
            self.turn = next(self.turns)
        except StopIteration as end:
            completed = self.turn.progress >= 1 if self.director is not None else end.value.completed
            self.met += int(completed)
            self.record("goal_finished" if self.director is not None else "episode_finished", objective_met=completed)
            self.line("Objective met." if completed else "Objective missed.")
            self.turns = None
            if self.number == self.episodes:
                self.finished = True
                self.status.configure(text=f"Finished   •   {self.met}/{self.episodes} objectives met   •   {self.verified} verified effects across {self.decisions} decisions")
                self.record("session_finished", objectives_met=self.met, decisions=self.decisions, verified_effects=self.verified)
                self.pause.state(["disabled"])
                self.step.state(["disabled"])
                return
        else:
            turn = self.turn
            receipt = action_receipt(turn)
            if self.director is not None:
                receipt["actor"] = "Regent self-directed planner"
            self.decisions += 1
            self.verified += int(receipt["verdict"] == "Verified")
            self.record("decision", decision_id=f"{self.number}.{self.decisions}", progress=turn.progress, **receipt)
            unit = "Chosen goal" if self.director is not None else "Episode"
            self.status.configure(text=f"{unit} {self.number}/{self.episodes}   •   Tick {turn.tick}   •   Objective {turn.progress:.0%}   •   City level {turn.after.city_level}")
            self.draw_map()
            for march in turn.after.marches:
                troops = ", ".join(f"{u.count:,} {u.unit_type} T{u.tier}" if u.count is not None else f"? {u.unit_type}" for u in march.troops)
                activity = march.status.value.replace("_", " ").title()
                if march.status == MarchStatus.GATHERING and march.target_resource_type:
                    activity += " " + march.target_resource_type.value.lower()
                row = (march.march_id, march.commander or "Unassigned", troops, activity,
                       f"{march.current_load:,}", march_timer(march, turn))
                iid = str(march.march_id)
                if self.table.exists(iid):
                    self.table.item(iid, values=row)
                else:
                    self.table.insert("", "end", iid=iid, values=row)
            detail = receipt.get("reason") or ""
            if "actual" in receipt:
                detail = f"{receipt['field']} = {receipt['actual']}   |   if waiting = {receipt['if_waited']}"
            self.line(f"{turn.tick:>2}   {turn.choice:<13} {receipt['verdict']:<9} {detail}")
        if self.running:
            self.timer = self.root.after(950, self.advance)

    def toggle(self):
        self.running = not self.running
        self.pause.configure(text="Pause" if self.running else "Resume")
        if self.running:
            self.advance()
        elif self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def single_step(self):
        if self.running:
            self.toggle()
        self.advance()

    def close(self):
        if not self.finished:
            self.record("session_closed", decisions=self.decisions)
        self.log.close()
        self.root.destroy()


def main(argv):
    import tkinter as tk

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--scripted", action="store_true", help="run the original assigned benchmark objectives")
    args = parser.parse_args(argv)
    if not 1 <= args.episodes <= 1000:
        parser.error("--episodes must be between 1 and 1000")
    root = tk.Tk()
    folder = SESSIONS / uuid4().hex
    folder.mkdir(parents=True)
    Companion(root, args.episodes, args.seed, folder, scripted=args.scripted)
    root.mainloop()
