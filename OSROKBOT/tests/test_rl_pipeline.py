from importlib.util import find_spec
import json
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest


# setup.ps1 also runs the base suite in installations without the optional RL packages.
HAS_RL = all(find_spec(name) is not None for name in ("gymnasium", "filelock", "PIL", "numpy", "pydantic"))


class FaultBackend:
    actions = ("wait", "lose", "hang", "crash")

    def __init__(self):
        self.focus = True

    def ready(self):
        return self.focus

    def reset(self, seed):
        return {}

    def capture(self):
        import numpy as np
        return np.zeros((84, 84), dtype=np.uint8)

    def press(self, action):
        if action == "lose":
            self.focus = False
        if action == "hang":
            time.sleep(10)
        if action == "crash":
            import os
            os._exit(19)  # Only the isolated test worker exits.

    def outcome(self, previous, current):
        return 0.0, False, False, {}

    def close(self):
        pass


@unittest.skipUnless(HAS_RL, "optional RL dependencies")
class PipelineTests(unittest.TestCase):
    def screen(self):
        from rl.config import Screen
        from rl.screen import ScreenEnv
        config = Screen(kind="screen", backend=f"{__name__}:FaultBackend", actions=list(FaultBackend.actions),
                        reward="transition", frozen_steps=2)
        stop = mp.get_context("spawn").Event()
        env = ScreenEnv(config, stop)
        self.addCleanup(env.close)
        env.reset(seed=1)
        return env, stop

    def test_frozen_frames_and_lost_focus(self):
        from rl.screen import ScreenFault
        env, _ = self.screen()
        env.step(0)
        with self.assertRaisesRegex(ScreenFault, "unchanged"):
            env.step(0)
        other, _ = self.screen()
        with self.assertRaisesRegex(ScreenFault, "Target lost"):
            other.step(1)

    def test_backend_hang_and_crash(self):
        from rl.screen import ScreenFault
        for action, message in ((2, "timed out"), (3, "exited")):
            with self.subTest(action=action):
                env, _ = self.screen()
                env.settings.timeout_seconds = 0.4
                with self.assertRaisesRegex(ScreenFault, message):
                    env.step(action)

    def test_stop_prevents_next_press(self):
        from rl.screen import StopRequested
        env, stop = self.screen()
        stop.set()
        with self.assertRaises(StopRequested):
            env.step(2)

    @unittest.skipUnless(find_spec("mss") and find_spec("cv2"), "optional Windows capture dependencies")
    def test_blank_window_fallback_and_window_replacement(self):
        import numpy as np
        from unittest.mock import Mock
        from rl.screen import NamedWindowFrames, ScreenFault
        frames = NamedWindowFrames("Local game")
        frames.capture = Mock()
        frames.capture.named_client.return_value = (1, 12, 12)
        frames.bind()
        frames.capture.grab_named_rois.return_value = {"client": np.zeros((12, 12, 3), dtype=np.uint8)}
        bgr = np.full((12, 12, 3), [1, 2, 3], dtype=np.uint8)
        frames.capture.sample_graphics_rois.return_value = [{"client": bgr}]
        self.assertEqual(frames.grab()[0, 0].tolist(), [3, 2, 1])
        frames.capture.named_client.return_value = (2, 12, 12)
        with self.assertRaises(ScreenFault):
            frames.check()

    def test_incomplete_publication_and_lower_scores_keep_previous_best(self):
        from rl.runner import publish
        from unittest.mock import Mock
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            model = Mock(num_timesteps=32)
            model.save.side_effect = lambda path: path.write_bytes(b"test")
            history = {"baseline": {"random": [0, 0], "seeds": [1000001, 1000002]}, "best_score": None}
            publish(folder, model, [8, 8], history)
            first = history["best"]
            model.num_timesteps = 64
            publish(folder, model, [2, 2], history)
            self.assertEqual(history["best"], first)
            previous = json.loads((folder / "state.json").read_text())
            model.save.side_effect = OSError("disk full")
            with self.assertRaises(OSError):
                publish(folder, model, [10, 10], history)
            self.assertEqual(json.loads((folder / "state.json").read_text()), previous)

    def test_missing_reward_and_action_map_rejected(self):
        from rl.config import GameConfig
        config = json.loads((Path(__file__).resolve().parents[1] / "config/rl-screen-cartpole.json").read_text())
        for field in ("reward", "actions"):
            with self.subTest(field=field):
                invalid = dict(config, adapter=config["adapter"].copy())
                del invalid["adapter"][field]
                with self.assertRaises(ValueError):
                    GameConfig.model_validate(invalid)
