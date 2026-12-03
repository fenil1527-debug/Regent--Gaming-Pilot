from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from autoplay import SCOPE, play
from evaluation.benchmark_runner import train_seed
from learning.checkpoint import load_checkpoint, save_checkpoint
from learning.hybrid_agent import Policy
from learning.replay_memory import TrajectoryQuality, Transition
from learning.verified_rules import Prerequisite
from schema.game_state import ObservationStatus
from simulator.engine import SimActionType
from simulator.event_budget import Budget, BudgetLesson, play_round


MAIN = Path(__file__).resolve().parents[1] / "main.py"


class PlannerMemoryTests(unittest.TestCase):
    def test_restored_decision_and_paired_unseen_budgets_in_fresh_process(self):
        with TemporaryDirectory() as tmp:
            session = Path(tmp) / "proof"
            cmd = [sys.executable, str(MAIN), "memory-proof"]
            subprocess.run([*cmd, "learn", "--session", str(session)], check=True, capture_output=True)
            saved = (session / "planner.json").read_bytes()
            subprocess.run([*cmd, "compare", "--session", str(session)], check=True, capture_output=True)
            report = json.loads((session / "comparison.json").read_bytes())
            self.assertTrue(report["restart_verified"] and report["passed"])
            self.assertEqual(saved, (session / "planner.json").read_bytes())
            self.assertEqual(report["paired"]["events"]["losses"], 0)
            self.assertEqual(sum(report["paired"]["power"].values()), 256)
            self.assertTrue(all(Budget(**row["scenario"]) != Budget() for row in report["rounds"]))
            both, hopeless, reserve, more_valuable_upgrade = report["rounds"][:4]
            self.assertEqual([r["on"]["action"] for r in (both, hopeless, reserve, more_valuable_upgrade)],
                             ["buy", "buy", "save", "buy"])
            self.assertTrue(both["on"]["entered"])
            self.assertFalse(hopeless["on"]["entered"])

    def test_unknown_cause_and_irrelevant_spending_do_not_become_lessons(self):
        scenario = Budget()
        actual = play_round(scenario, "buy")
        self.assertIsNone(BudgetLesson.verify(scenario, replace(actual, gold_at_entry=1)))
        for other in (replace(scenario, entry_cost=110), replace(scenario, gold=160)):
            self.assertIsNone(BudgetLesson.verify(other, play_round(other, "buy")))

    def test_partial_round_retries_with_the_same_log_and_learned_state(self):
        with TemporaryDirectory() as tmp:
            uninterrupted = Path(tmp) / "full"
            recovered = Path(tmp) / "resumed"
            uninterrupted.mkdir()
            recovered.mkdir()
            play(uninterrupted, 5, 31, delay=0)
            play(recovered, 2, 31, delay=0)
            with patch("autoplay.run_episode", side_effect=InterruptedError("interrupted at round start")):
                with self.assertRaises(InterruptedError):
                    play(recovered, 5, None, resume=True, delay=0)
            previous = (recovered / "planner.json").read_bytes()
            with patch("learning.checkpoint.os.replace", side_effect=OSError("interrupted checkpoint write")):
                with self.assertRaises(OSError):
                    play(recovered, None, None, resume=True, delay=0)
            self.assertEqual(previous, (recovered / "planner.json").read_bytes())
            play(recovered, None, None, resume=True, delay=0)
            self.assertEqual((uninterrupted / "events.jsonl").read_bytes(), (recovered / "events.jsonl").read_bytes())
            self.assertEqual(json.loads((uninterrupted / "planner.json").read_bytes()),
                             json.loads((recovered / "planner.json").read_bytes()))

    def test_full_policy_checkpoint_including_quarantine_and_contradicted_rules(self):
        with TemporaryDirectory() as tmp:
            agent, _ = train_seed(Policy.HYBRID, 17, 8, None)
            rule = Prerequisite(**SCOPE, action=SimActionType.TRAIN_TROOPS, minimum_city_level=5)
            agent.rules.record_evidence(rule, "example", supports=False, status=ObservationStatus.VERIFIED)
            agent.replay.admit([Transition((1,), "wait", 0, (2,), ())], TrajectoryQuality.UNCERTAIN)
            path = Path(tmp) / "planner.json"
            save_checkpoint(path, agent, {"next_round": 9})
            restored, progress = load_checkpoint(path, **SCOPE)
            self.assertEqual(progress["next_round"], 9)
            for name in ("q", "failure_counts", "training_episodes"):
                self.assertEqual(getattr(agent, name), getattr(restored, name))
            self.assertEqual(dict(agent.rules.evidence_items()), dict(restored.rules.evidence_items()))
            self.assertIs(restored.rules, restored.diagnostics.rules)
            for name in ("recent", "milestones", "quarantine"):
                self.assertEqual(getattr(agent.replay, name), getattr(restored.replay, name))
            self.assertEqual(agent.rng.random(), restored.rng.random())
            with self.assertRaises(ValueError):
                load_checkpoint(path, game="different", version=SCOPE["version"])

    def test_benchmark_resumes_and_evaluates_the_same_trained_agent(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            train_seed(Policy.HYBRID, 17, 2, directory)
            restored, history = train_seed(Policy.HYBRID, 17, 6, directory)
            full, expected = train_seed(Policy.HYBRID, 17, 6, None)
            self.assertEqual(history, expected)
            self.assertEqual(restored.q, full.q)
            self.assertEqual(restored.rng.getstate(), full.rng.getstate())
