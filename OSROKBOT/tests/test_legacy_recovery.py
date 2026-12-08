from unittest import TestCase
from unittest.mock import Mock, patch
from Classes import state_machine as sm


class RecoveryTests(TestCase):
    def test_live_recovery_requires_window_without_stealing_focus(self):
        for handler, expected in [(None, False), (Mock(), True)]:
            machine = sm.StateMachine()
            with patch.object(sm.global_vars, 'CURRENT_OPERATIONAL_STATE', 'DEGRADED'), patch.object(machine, '_get_window_handler', return_value=handler), patch.object(machine, '_log_event'):
                self.assertEqual(machine._attempt_degraded_recovery(), expected)
                self.assertEqual(machine._get_op_state(), 'RUNNING' if expected else 'SAFE_STOPPED')
            if handler:
                handler.activate_window.assert_not_called()
