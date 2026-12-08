import unittest
from memory import ReservationManager
from schema.game_state import FourTierResourceAccount, ResourceType


class InvalidReservationTests(unittest.TestCase):
    def test_invalid_amount_leaves_ledger_usable(self):
        ledger = ReservationManager()
        account = FourTierResourceAccount(resource_type=ResourceType.FOOD, available=50)
        ledger.register_account(account)
        for amount in (float("nan"), float("inf"), 0.5, True, "5", None):
            with self.subTest(amount=amount):
                self.assertIsNone(ledger.reserve(ResourceType.FOOD, amount))
                self.assertEqual(account.reserved, 0)
        self.assertIsNotNone(ledger.reserve(ResourceType.FOOD, 50))
