import time
import threading
from action_sets import ActionSets
from signal_emitter import SignalEmitter
import keyboard
import pygetwindow as gw
from PyQt5.QtCore import pyqtSignal

class OSROKBOT:
    def __init__(self, window_title, delay=1):
        
        self.window_title = window_title
        self.delay = delay
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.signal_emitter = SignalEmitter()
        self.is_running = False
        self.all_threads_joined = True  # New flag

    def run(self, state_machines):
        self.stop_event.clear()  # Clear the stop event here
        self.all_threads_joined = False  # Set the flag to False since threads are going to run

        def run_single_machine(machine):
            while not self.stop_event.is_set():
                if not self.pause_event.is_set():
                    if machine.current_state is None or machine._get_op_state() in ("SAFE_STOPPED", "TERMINATED"):
                        break
                    machine.execute()
                self.stop_event.wait(max(self.delay, 0.01))

        threads = [threading.Thread(target=run_single_machine, args=(machine,)) for machine in state_machines]
        
        for t in threads:
            t.start()

        for t in threads:
            t.join()

        self.all_threads_joined = True  # Set the flag to True since all threads have joined
        self.is_running = False

    def start(self, steps):
        if self.is_running or not self.all_threads_joined:  # Check if it is already running or old threads haven't stopped
            return

        self.is_running = True  # Set to True when starting
        threading.Thread(target=self.run, args=(steps,)).start()

    def stop(self):
        self.stop_event.set()
        self.is_running = False  # Set to False when stopping

    def toggle_pause(self):
        if self.pause_event.is_set():
            self.pause_event.clear()  # Resume
        else:
            self.pause_event.set()  # Pause
        self.signal_emitter.pause_toggled.emit(self.pause_event.is_set())  # Emit the signal using the signal emitter

    def is_paused(self):
        return self.pause_event.is_set()
