import unittest

from companion import action_receipt
from evaluation.benchmark_runner import TRAINING, episode_turns
from learning.hybrid_agent import Policy, StrategyPolicy


class CompanionTests(unittest.TestCase):
    def simulate(self, compare):
        policy = StrategyPolicy(Policy.HYBRID, 17, game="regent-sandbox", version="0.1")
        return list(episode_turns(policy, TRAINING[1], 17, training=True, compare_wait=compare))

    def test_wait_comparison_preserves_the_original_run(self):
        traced = self.simulate(True)
        original = self.simulate(False)
        self.assertEqual([(t.choice, t.after, t.progress) for t in traced],
                         [(t.choice, t.after, t.progress) for t in original])

    def test_march_order_and_passive_progress_get_different_credit(self):
        turns = self.simulate(True)
        first = next(t for t in turns if t.choice == "gather_wood" and t.outcome["success"])
        receipt = action_receipt(first)
        self.assertEqual(receipt["verdict"], "Verified")
        self.assertNotEqual(receipt["actual"], receipt["if_waited"])
        self.assertEqual(receipt["march"], first.action.march_id)
        for turn in turns:
            if turn.choice == "wait":
                self.assertEqual(action_receipt(turn)["verdict"], "Wait")
