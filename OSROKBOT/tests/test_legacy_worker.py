import importlib.util
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import Mock, patch


def load_worker():
    spec = importlib.util.spec_from_file_location("regent_worker_test", Path(__file__).resolve().parents[1] / "Classes/OS_ROKBOT.py")
    module = importlib.util.module_from_spec(spec)
    modules = {k: Mock() for k in ("action_sets", "signal_emitter", "keyboard", "pygetwindow", "PyQt5", "PyQt5.QtCore")}
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


class WorkerTests(TestCase):
    def test_failed_tick_waits_and_safe_stop_ends_thread(self):
        bot = load_worker().OSROKBOT("sim", delay=1)
        machine = Mock(current_state="retry")
        machine._get_op_state.side_effect = ["RUNNING", "SAFE_STOPPED"]
        machine.execute.return_value = False
        with patch.object(bot.stop_event, "wait") as wait:
            bot.run([machine])
        machine.execute.assert_called_once()
        wait.assert_called_once_with(1)

    def test_stop_between_start_and_worker_entry_is_preserved(self):
        module = load_worker()
        bot = module.OSROKBOT("sim")
        machine = Mock()
        with patch.object(module.threading, "Thread") as thread:
            bot.start([machine])
            bot.stop()
            bot.start([machine])
            thread.assert_called_once()
        bot.run([machine])
        machine.execute.assert_not_called()
        self.assertTrue(bot.all_threads_joined)
