import unittest
from unittest.mock import Mock, patch

from Classes.Actions.action import Action, global_vars


class LegacyActionTests(unittest.TestCase):
    def test_subclass_without_base_constructor_can_emit_advice(self):
        class ManualClickAction(Action):
            def __init__(self):
                self.delay = 0

            def execute(self):
                raise AssertionError("advisory mode dispatched input")

        action = ManualClickAction()
        emitter = Mock()
        with patch.object(global_vars, "OPERATING_MODE", "LIVE_ADVISORY_MODE"), patch("builtins.open", unittest.mock.mock_open()):
            self.assertTrue(action.execute_safely(emitter))
        self.assertIn("ManualClickAction", emitter.emit_log.call_args.args[0])
