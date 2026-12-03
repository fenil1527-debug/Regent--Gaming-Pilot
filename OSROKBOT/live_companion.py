"""Watch the resource advisor and its source pixels in a desktop window."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from resource_advisor import COMPACT_RESOURCES, budget_summary


def watch(game, snapshot, costs):
    root = tk.Tk()
    title = f"Regent Companion | {game}"
    root.title(title)
    panel = ttk.Frame(root, padding=16)
    panel.pack(fill="both", expand=True)
    header = ttk.Frame(panel)
    header.pack(fill="x")
    ttk.Label(header, text=f"{game}  ·  Live advisor",
              font=("Segoe UI", 15, "bold")).pack(side="left")
    keep_on_top = tk.BooleanVar(root, value=True)
    root.attributes("-topmost", keep_on_top.get())
    ttk.Checkbutton(header, text="Keep on top", variable=keep_on_top,
                    command=lambda: root.attributes("-topmost", keep_on_top.get())).pack(side="right", padx=(12, 0))
    ttk.Label(panel, text="Game window capture  ·  Read-only").pack(anchor="w")
    preview = ttk.Label(panel)
    preview.pack(anchor="e", pady=(12, 8))
    reading = ttk.Label(panel, text="Reading the city resource bar…", font=("Consolas", 12))
    reading.pack(anchor="w")
    status = ttk.Label(panel, wraplength=480)
    status.pack(anchor="w", pady=(12, 0))
    ttk.Label(panel, text="Each value requires two matching high-confidence reads in three frames.",
              wraplength=480).pack(anchor="w", pady=(2, 0))
    root.minsize(520, 235)

    # Keep capture and OCR off the Tk thread. Schedule the next sample only after this one finishes.
    worker = ThreadPoolExecutor(max_workers=1)

    def sample():
        future = worker.submit(snapshot)

        def display():
            if not future.done():
                root.after(100, display)
                return
            retry = True
            try:
                bar, balances, message = future.result()
            except (RuntimeError, OSError) as exc:
                bar, balances, message = None, {}, str(exc)
            except Exception as exc:
                retry = False
                bar, balances, message = None, {}, f"Reader stopped. {exc}"

            photo = None
            if bar is not None:
                # OpenCV supplies BGR. Display the last frame from the same batch as the OCR votes.
                crop = Image.fromarray(bar[:, :, ::-1])
                crop.thumbnail((560, 90), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(crop)
            preview.configure(image=photo if photo is not None else "")
            preview.image = photo
            now = datetime.now().strftime("%H:%M:%S")
            if balances:
                reading.configure(text=budget_summary(balances, costs))
                count = sum(value is not None for value in balances.values())
                status.configure(text=f"{now}   ·   {count}/{len(COMPACT_RESOURCES)} counters confirmed this sample")
                root.title(f"{title} | {count}/{len(COMPACT_RESOURCES)} at {now}")
            else:
                state = "Awaiting a readable city HUD" if retry else "Reader stopped"
                reading.configure(text=state)
                status.configure(text=f"{now}   ·   {message}")
                root.title(f"{title} | {state}")
            if retry:
                root.after(3000, sample)

        root.after(100, display)

    root.after(0, sample)
    try:
        root.mainloop()
    finally:
        worker.shutdown(wait=True, cancel_futures=True)
