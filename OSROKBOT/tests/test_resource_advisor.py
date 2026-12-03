from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from resource_advisor import budget_summary, read_balances, resource_cost
from schema.resource_amount import parse_resource_amount
from schema.game_state import ResourceType
from simulator.adapters import ROKLiveAdapter


class ResourceAdvisorTests(unittest.TestCase):
    def test_hidden_currency_cannot_cover_a_budget(self):
        self.assertEqual(resource_cost("gems=350"), ("gems", 350))
        result = budget_summary({"gems": 350}, {"gold": 100}, hidden=("stone", "gold"))
        self.assertIn("Not shown on this HUD", result)
        self.assertNotIn("cover the entered cost", result)

    @unittest.skipUnless(find_spec("cv2") and find_spec("mss"), "requires advisor dependencies")
    def test_compact_bar_requires_all_three_landmarks_and_scales(self):
        import cv2
        import numpy as np
        from perception.resource_bar import compact_counters

        bar = np.zeros((90, 700, 3), dtype=np.uint8)
        # Icon centers have a 110px pitch; the final icon is 100px from the edge.
        bar[6:21, 366:394] = (0, 220, 255)
        bar[21:36, 366:394] = (20, 180, 20)
        bar[6:36, 476:504] = (40, 110, 210)
        bar[6:36, 586:614] = (0, 0, 230)
        for center, brightness in ((380, 80), (490, 100), (600, 120)):
            bar[8:35, center+17:center+87] = brightness
        for scale in (0.75, 1, 1.25):
            crops = compact_counters(cv2.resize(bar, None, fx=scale, fy=scale))
            for name, brightness in (("food", 80), ("wood", 100), ("gems", 120)):
                self.assertEqual(int(np.median(crops[f"{name}_counter"])), brightness)
        bar[:, 476:504] = 0
        self.assertEqual(compact_counters(bar), {})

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
