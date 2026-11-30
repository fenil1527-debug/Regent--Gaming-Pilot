import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch

from evaluation.benchmark_runner import HELD_OUT, run_episode
from learning.failure_diagnostics import FailureDiagnostics
from learning.hybrid_agent import Policy, StrategyPolicy, bounded_penalty
from learning.replay_memory import ReplayMemory, TrajectoryQuality, Transition
from learning.verified_rules import Prerequisite, VerifiedRules
from memory import BalanceReading, EventStreamer, HybridRetriever, ReservationManager, ReservationStatus
from schema.game_state import FourTierResourceAccount, GameState, ObservationStatus, ResourceType
from simulator.adapters import ROKLiveAdapter
from simulator.engine import FailureKind, SimAction, SimActionType, StrategySimulator


VERIFIED = ObservationStatus.VERIFIED
SCOPE = {"game": "sandbox", "version": "0.1"}


class LearningTests(unittest.TestCase):
    def test_sixth_prerequisite_attempt_is_blocked(self):
        sim = StrategySimulator(grid_radius=1, training_min_city_level=3)
        sim.city_level = 2
        rules = VerifiedRules()
        diagnostics = FailureDiagnostics(rules, **SCOPE)
        action = SimAction(SimActionType.TRAIN_TROOPS)
        rule = Prerequisite(**SCOPE, action=action.action_type, minimum_city_level=3)
        for attempt in range(5):
            before = sim.get_state()
            outcome = rules.step(sim, action, **SCOPE)[4]
            self.assertEqual(outcome["failures"], [FailureKind.ACTION])
            for _ in range(2):
                diagnostics.observe(before, action, outcome, event_id=str(attempt))
            self.assertEqual(rules.is_verified(rule), attempt == 4)

        blocked = rules.step(sim, action, **SCOPE)[4]
        self.assertIn("blocked_reason", blocked)
        self.assertEqual(sim.tick_count, 5)
        self.assertIsNone(rules.rejection_reason(sim.get_state(), action, game="sandbox", version="0.2"))
        sim.training_min_city_level = 2
        before = sim.get_state()
        diagnostics.observe(before, action, sim.step(action)[4], event_id="counterexample")
        self.assertFalse(rules.is_verified(rule))

    def test_quarantine_blocks_training_and_milestones_are_protected(self):
        policy = StrategyPolicy(Policy.HYBRID, 7, **SCOPE)
        transition = Transition(("state",), "wait", 1.0, ("end",), (), milestone=True)
        policy.finish_training([transition], TrajectoryQuality.UNCERTAIN)
        self.assertFalse(policy.q)
        self.assertEqual(len(policy.replay.quarantine), 1)

        memory = ReplayMemory(capacity=10)
        ordinary = Transition(("other",), "wait", 0.0, (), ())
        memory.admit([transition, ordinary], TrajectoryQuality.TRUSTED)
        memory.admit([ordinary] * 50, TrajectoryQuality.TRUSTED)
        self.assertIn(transition, memory.sample(Random(7), 5))
        self.assertEqual(len(memory.recent) + len(memory.milestones), 9)
        self.assertEqual(memory.milestones.maxlen, 2)

    def test_reward_penalty_bounds(self):
        self.assertGreater(bounded_penalty(VERIFIED, 2), bounded_penalty(VERIFIED, 1))
        self.assertEqual(bounded_penalty(VERIFIED, 100_000), 2.0)
        self.assertEqual(bounded_penalty(ObservationStatus.UNKNOWN, 100_000), 0.0)

    def test_planner_protects_budget_for_known_prerequisites(self):
        policy = StrategyPolicy(Policy.HYBRID, 7, **SCOPE)
        training = SimActionType.TRAIN_TROOPS
        rule = Prerequisite(**SCOPE, action=training, minimum_city_level=3)
        for event in range(5):
            policy.rules.record_evidence(rule, str(event), supports=True, status=VERIFIED)

        sim = StrategySimulator(grid_radius=2, seed=12)
        options = policy.options(sim.get_state(), (0, 1_000, 0, 0))
        self.assertEqual(set(options), {"wait", "upgrade"})
        sim.city_level = 3
        options = policy.options(sim.get_state(), (0, 1_000, 0, 0))
        self.assertEqual(set(options), {"wait", "train"})

    def test_held_out_evaluation_does_not_train(self):
        policy = StrategyPolicy(Policy.HYBRID, 7, **SCOPE)
        run_episode(policy, HELD_OUT[2], 133, training=False)
        self.assertFalse(policy.q)
        self.assertFalse(policy.failure_counts)
        self.assertFalse(policy.replay.recent)
        self.assertFalse(policy.rules.prerequisites(**SCOPE, action=SimActionType.TRAIN_TROOPS))


class SimulatorTests(unittest.TestCase):
    def test_same_seed_and_actions_produce_same_observations_and_rewards(self):
        sim = StrategySimulator(grid_radius=2, seed=12)

        def trajectory():
            state = sim.reset()
            camp = next(tile for tile in state.tiles.values() if tile.tile_type.value == "BARBARIAN_CAMP")
            actions = [
                SimAction(SimActionType.DISPATCH_ATTACK_MARCH, march_id=1, target_x=camp.x, target_y=camp.y),
                *(SimAction(SimActionType.NOOP) for _ in range(8)),
            ]
            return [(state.model_dump(), reward, terminal, timeout, info)
                    for state, reward, terminal, timeout, info in (
                        sim.step(action) for action in actions
                    )]

        self.assertEqual(trajectory(), trajectory())

    def test_city_projects_queue_and_complete(self):
        sim = StrategySimulator(grid_radius=1, upgrade_duration=2)
        rules = VerifiedRules()
        upgrade = SimAction(SimActionType.UPGRADE_BUILDING)
        research = SimAction(SimActionType.RESEARCH)
        wait = SimAction(SimActionType.NOOP)
        pending, *_ = rules.step(sim, upgrade, **SCOPE)
        self.assertEqual(pending.city_level, 1)
        self.assertIn("queue", rules.step(sim, research, **SCOPE)[4]["blocked_reason"])
        self.assertEqual(rules.step(sim, wait, **SCOPE)[0].city_level, 2)
        self.assertTrue(rules.step(sim, research, **SCOPE)[4]["success"])
        rules.step(sim, wait, **SCOPE)
        self.assertEqual(rules.step(sim, wait, **SCOPE)[0].research_level, 1)
        self.assertEqual(pending.city_level, 1)

    def test_terminal_state_does_not_advance(self):
        sim = StrategySimulator(grid_radius=1)
        sim.idle_reserve_troops = 0
        for march in sim.marches.values():
            for troop in march.troops:
                troop.count = 0
        for account in sim.resources.values():
            account.available = 0
        _, _, terminal, _, outcome = sim.step(SimAction(SimActionType.NOOP))
        self.assertTrue(terminal)
        self.assertEqual(sim.tick_count, 0)
        self.assertEqual(outcome["failures"], [FailureKind.TERMINAL])


class MemoryTests(unittest.TestCase):
    def test_expired_undispatched_reservation_releases(self):
        manager, account = self.ledger()
        key = manager.reserve(ResourceType.FOOD, 10_000)
        deadline = manager.reservations[key].expires_at
        self.assertEqual(manager.reconcile_and_recover_deadlocks(deadline), [key])
        self.assertEqual((account.reserved, account.available), (0, 50_000))

    def test_uncertain_dispatch_requires_two_fresh_distinct_frames(self):
        for balance, status, expended in (
            (50_000, ReservationStatus.RELEASED, 0),
            (40_000, ReservationStatus.COMMITTED, 10_000),
        ):
            with self.subTest(balance=balance):
                manager, account = self.ledger()
                key = manager.reserve(ResourceType.FOOD, 10_000)
                self.assertTrue(manager.commit(key, expend_immediately=False))
                expiry = manager.reservations[key].expires_at
                now = expiry + 0.5
                self.assertEqual(manager.reconcile_and_recover_deadlocks(now), [])
                self.assertIsNone(manager.reserve(ResourceType.FOOD, 10_000))
                first = BalanceReading(ResourceType.FOOD, balance, 0.95, VERIFIED, expiry + 0.1)
                stale = BalanceReading(ResourceType.FOOD, balance, 0.95, VERIFIED, expiry - 0.1)
                second = BalanceReading(ResourceType.FOOD, balance, 0.95, VERIFIED, expiry + 0.2)
                self.assertIsNone(manager.reconcile_uncertain_reservation(key, [first, first, stale], current_time=now))
                self.assertEqual(manager.reconcile_uncertain_reservation(key, [first, stale, second], current_time=now), status)
                self.assertEqual((account.committed, account.available, account.expended), (0, balance, expended))
                self.assertIsNone(manager.reconcile_uncertain_reservation(key, [first, second], current_time=now))

    @staticmethod
    def ledger():
        manager = ReservationManager()
        account = FourTierResourceAccount(
            resource_type=ResourceType.FOOD, available=50_000, confidence=0.95, status=VERIFIED,
        )
        manager.register_account(account)
        return manager, account

    def test_live_telemetry_preserves_verified_zero_and_expires(self):
        state = ROKLiveAdapter().ingest({
            "food": {"text": "0", "conf": 0.95}, "wood": {"text": "100", "conf": 0.70},
            "march_count": "0/5",
        })
        self.assertEqual(state.get_effective_liquid_resource(ResourceType.FOOD), 0)
        self.assertIsNone(state.get_effective_liquid_resource(ResourceType.WOOD))
        with patch("schema.game_state.time.monotonic", return_value=monotonic() + 16):
            self.assertFalse(state.is_fresh())
            self.assertIsNone(state.get_effective_liquid_resource(ResourceType.FOOD))

    def test_unexplained_balance_drop_requires_confirmation(self):
        adapter = ROKLiveAdapter()
        observed = {"food": {"text": "50000", "conf": 0.95}, "march_count": "0/5"}
        with patch("simulator.adapters.time.monotonic", return_value=10):
            self.assertEqual(adapter.ingest(observed).global_status, VERIFIED)
        observed["food"]["text"] = "20000"
        with patch("simulator.adapters.time.monotonic", return_value=10.1):
            state = adapter.ingest(observed)
            self.assertEqual(state.observation_conflicts, [ResourceType.FOOD])
            self.assertEqual(state.global_status, ObservationStatus.UNCERTAIN)
            self.assertIsNone(state.get_effective_liquid_resource(ResourceType.FOOD))
        with patch("simulator.adapters.time.monotonic", return_value=10.2):
            self.assertEqual(adapter.ingest(observed).get_effective_liquid_resource(ResourceType.FOOD), 20_000)

    def test_hybrid_retrieval_evicts_rules_and_preserves_unknown(self):
        state = GameState()
        retriever = HybridRetriever(max_buffer_size=1)
        self.assertEqual(retriever.extract_state_vector(state), [None] * 6)
        retriever.record_transition(state, "wait", "unknown", 0, rule_tag="old")
        retriever.record_transition(state, "wait", "unknown", 0, rule_tag="new")
        self.assertEqual(retriever.query_by_rule("old"), [])
        self.assertEqual(len(retriever.query_by_rule("new")), 1)

    def test_oversized_event_remains_valid_json(self):
        with TemporaryDirectory() as directory:
            path = Path(directory, "events.jsonl")
            streamer = EventStreamer(path)
            record = streamer.log("α" * 2_000, "β" * 2_000, {"value": "γ" * 2_000})
            data = path.read_bytes().strip()
            self.assertLessEqual(len(data), 1_000)
            self.assertEqual(json.loads(data), record)


if __name__ == "__main__":
    unittest.main()
