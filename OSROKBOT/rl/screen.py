"""A Gymnasium adapter for a target-owned, synchronous screen controller."""

import math
import multiprocessing as mp
from time import monotonic

import gymnasium as gym
import numpy as np
from PIL import Image

from rl.config import resolve


class ScreenFault(RuntimeError):
    """The current episode is unusable. Restart the backend from a clean state."""


class StopRequested(Exception):
    pass


def pixels(frame):
    image = np.asarray(frame)
    if image.dtype != np.uint8 or not (image.ndim == 2 or image.ndim == 3 and image.shape[2] == 3):
        raise ValueError("capture() must return a grayscale or RGB uint8 image")
    small = Image.fromarray(image).convert("L").resize((84, 84), Image.Resampling.BILINEAR)
    return np.asarray(small)


class NamedWindowFrames:
    """Use Regent's existing client-only capture for an offline backend."""

    def __init__(self, title):
        from perception.window_capture import WindowCapture
        self.capture = WindowCapture
        self.title = title
        self.client = None

    def bind(self):
        try:
            self.client = self.capture.named_client(self.title)
        except RuntimeError as exc:
            raise ScreenFault(str(exc)) from exc

    def check(self):
        try:
            current = self.capture.named_client(self.title)
        except RuntimeError as exc:
            raise ScreenFault(str(exc)) from exc
        if current != self.client:
            raise ScreenFault("Game window changed during the episode")

    def grab(self):
        roi = {"client": (0, 0, 1, 1)}
        try:
            image = self.capture.grab_named_rois(self.title, self.client, roi)["client"]
            if not image.any():
                image = self.capture.sample_graphics_rois(self.title, self.client, roi)[-1]["client"]
        except (RuntimeError, OSError) as exc:
            raise ScreenFault(str(exc)) from exc
        return image[:, :, ::-1]


def screen_worker(pipe, settings, stop):
    backend = None
    try:
        backend = resolve(settings.backend)()
        window = NamedWindowFrames(settings.window_title) if settings.window_title else None
        if any(name not in backend.actions for name in settings.actions):
            raise ValueError("The configured action map contains an unsupported backend action.")
        for method in ("reset", "ready", "press", "outcome", "close"):
            if not callable(getattr(backend, method, None)):
                raise ValueError(f"Screen backend is missing {method}()")
        capture = window.grab if window else backend.capture
        pipe.send(("ok", None))
        previous = None
        while True:
            operation, arg = pipe.recv()
            if operation == "close" or stop.is_set():
                break
            if operation == "reset":
                info = backend.reset(arg)
                if not backend.ready():
                    raise ScreenFault("Target unavailable after reset")
                if window:
                    window.bind()
                previous = np.asarray(capture()).copy()
                pipe.send(("ok", (pixels(previous), info)))
                continue
            if not backend.ready():
                raise ScreenFault("Target lost before input")
            if window:
                window.check()
            if stop.is_set():
                break
            backend.press(settings.actions[arg])
            if not backend.ready():
                raise ScreenFault("Target lost after input")
            current = np.asarray(capture()).copy()
            reward, terminated, truncated, info = backend.outcome(previous, current)
            if (not math.isfinite(float(reward)) or not isinstance(info, dict)
                    or not all(isinstance(flag, (bool, np.bool_)) for flag in (terminated, truncated))):
                raise ValueError("Invalid reward, episode flag or info from screen backend")
            pipe.send(("ok", (pixels(current), float(reward), bool(terminated), bool(truncated), info)))
            previous = current
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        pipe.send(("fault" if isinstance(exc, (ScreenFault, OSError)) else "error", f"{type(exc).__name__}: {exc}"))
    finally:
        try:
            if backend is not None:
                backend.close()
        finally:
            pipe.close()


class ScreenEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, settings, stop):
        self.settings, self.stop = settings, stop
        self.observation_space = gym.spaces.Box(0, 255, (84, 84), dtype=np.uint8)
        self.action_space = gym.spaces.Discrete(len(settings.actions))
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.worker = ctx.Process(target=screen_worker, args=(child, settings, stop), daemon=True)
        self.worker.start()
        child.close()
        try:
            self._receive()
        except BaseException:
            self.close()
            raise

    def _receive(self):
        deadline = monotonic() + self.settings.timeout_seconds
        try:
            while not self.stop.is_set():
                if self.pipe.poll(0.03):
                    status, data = self.pipe.recv()
                    if status == "fault":
                        raise ScreenFault(data)
                    if status == "error":
                        raise ValueError(data)
                    return data
                if monotonic() >= deadline:
                    raise ScreenFault("Screen backend timed out")
        except (EOFError, OSError) as exc:
            if not self.stop.is_set():
                raise ScreenFault("Screen backend exited") from exc
        raise StopRequested()

    def _call(self, operation, arg):
        if self.stop.is_set():
            raise StopRequested()
        try:
            self.pipe.send((operation, arg))
        except (EOFError, OSError) as exc:
            raise ScreenFault("Lost connection to screen backend") from exc
        return self._receive()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        seed = seed if seed is not None else int(self.np_random.integers(0, 1_000_000))
        self.frame, info = self._call("reset", seed)
        self.identical = 0
        return self.frame.copy(), info

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action index {action}")
        frame, reward, terminated, truncated, info = self._call("step", int(action))
        self.identical = self.identical + 1 if np.array_equal(self.frame, frame) else 0
        self.frame = frame
        if self.identical >= self.settings.frozen_steps and not (terminated or truncated):
            raise ScreenFault("Screen remained unchanged across the configured number of actions")
        return frame.copy(), reward, terminated, truncated, info

    def render(self):
        return np.repeat(self.frame[:, :, None], 3, axis=2)

    def close(self):
        if self.worker.is_alive():
            try:
                self.pipe.send(("close", None))
            except OSError:
                pass
            self.worker.join(0.25)
            if self.worker.is_alive():
                self.worker.terminate()
        self.worker.join()
        self.pipe.close()
