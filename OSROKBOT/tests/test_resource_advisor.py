from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from resource_advisor import budget_summary, read_balances, resource_cost
from schema.resource_amount import parse_resource_amount
from schema.game_state import ResourceType
from simulator.adapters import ROKLiveAdapter


class ResourceAdvisorTests(unittest.TestCase):
    def test_resource_amounts_match_live_ingestion_and_costs(self):
        for token, expected in (("1,5M", 1_500_000), ("12,450", 12_450), ("240K", 240_000),
                                ("0.001K", 1), ("1,234.25K", 1_234_250)):
            with self.subTest(token=token):
                state = ROKLiveAdapter().ingest({"food": {"text": token, "conf": 0.96}})
                self.assertEqual(state.get_effective_liquid_resource(ResourceType.FOOD), expected)
                self.assertEqual(resource_cost(f"food={token}"), ("food", expected))
        for token in ("1,,25K", "3e4", "1.2.3M", "-10", "", None):
            with self.subTest(token=token):
                self.assertIsNone(parse_resource_amount(token))

    def test_window_budget_requires_two_verified_reads_per_resource(self):
        reader = Mock()
        reader.read_numeric_roi.side_effect = lambda key, crop: SimpleNamespace(
            status=crop[0], parsed_value=crop[1],
        )
        frames = [
            {"food_counter": ("VERIFIED", 0), "wood_counter": ("VERIFIED", 5)},
            {"food_counter": ("VERIFIED", 0), "wood_counter": ("VERIFIED", 6)},
            {"food_counter": ("UNKNOWN", None), "wood_counter": ("UNCERTAIN", 6)},
        ]
        balances = read_balances(frames, reader, lambda value: value, required_votes=2)
        self.assertEqual(balances, {"food": 0, "wood": None, "gold": None, "stone": None})
        result = budget_summary(balances, {"food": 1, "wood": 2})
        self.assertIn("short by 1", result)
        self.assertIn("Check the unread counters: wood", result)
        self.assertNotIn("cover the entered cost", result)

    def test_screenshot_budget_only_requires_requested_resources(self):
        balances = {"food": 100, "wood": 50, "stone": None, "gold": None}
        self.assertIn("cover the entered cost", budget_summary(balances, {"food": 100}))
        self.assertNotIn("cover the entered cost", budget_summary(balances, {"food": 100, "stone": 1}))
