"""A process-shared stop signal for the trainer, evaluator and screen worker."""

import ctypes
from ctypes import wintypes
from contextlib import contextmanager
import multiprocessing as mp
import os
from threading import Event, Thread


@contextmanager
def stop_signal(folder, screen):
    stop = mp.get_context("spawn").Event()
    done, ready = Event(), Event()
    errors = []

    def monitor():
        hotkey = screen and os.name == "nt"
        ui = ctypes.WinDLL("user32", use_last_error=True) if hotkey else None
        if hotkey and not ui.RegisterHotKey(None, 1, 0x0002 | 0x0004 | 0x4000, ord("Q")):
            errors.append(f"Could not register Ctrl+Shift+Q on the current desktop (Windows error {ctypes.get_last_error()}).")
            ready.set()
            return
        ready.set()
        try:
            msg = wintypes.MSG()
            while not done.wait(0.02):
                if (folder / "STOP").exists() or (hotkey and ui.PeekMessageW(ctypes.byref(msg), None, 0x0312, 0x0312, 1)):
                    stop.set()
                    return
        finally:
            if hotkey:
                ui.UnregisterHotKey(None, 1)

    thread = Thread(target=monitor, daemon=True)
    thread.start()
    ready.wait()
    try:
        if errors:
            raise RuntimeError(errors[0])
        if (folder / "STOP").exists():
            stop.set()
        yield stop
    finally:
        stop.set()
        done.set()
        thread.join()
