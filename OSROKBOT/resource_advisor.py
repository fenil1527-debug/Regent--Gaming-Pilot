"""Read-only resource budgeting from the Rise of Kingdoms HUD."""

import argparse
from collections import Counter
from pathlib import Path
import time

from schema.resource_amount import parse_resource_amount


RESOURCES = ("food", "wood", "stone", "gold")
COMPACT_RESOURCES = ("food", "wood", "gems")


def resource_cost(argument: str) -> tuple[str, int]:
    name, _, text = argument.partition("=")
    amount = parse_resource_amount(text)
    name = name.strip().lower()
    if name not in (*RESOURCES, "gems") or amount is None or amount <= 0:
        raise argparse.ArgumentTypeError("Use a resource and positive amount, such as food=25K.")
    return name, amount


def read_balances(frames, reader, preprocess, required_votes: int, *, resources=RESOURCES, diagnose=False) -> dict[str, int | None]:
    votes = {name: Counter() for name in resources}
    for index, crops in enumerate(frames, start=1):
        for name in resources:
            key = f"{name}_counter"
            if key in crops:
                observation = reader.read_numeric_roi(key, preprocess(crops[key]))
                if diagnose:
                    print(f"Frame {index} {name}: {observation.raw_text!r}, confidence {observation.confidence:.2f}, {observation.status}")
                if observation.status == "VERIFIED" and observation.parsed_value is not None:
                    votes[name][observation.parsed_value] += 1
    balances = {}
    for name, counts in votes.items():
        winner = counts.most_common(1)
        balances[name] = winner[0][0] if winner and winner[0][1] >= required_votes else None
    return balances


def budget_summary(balances: dict[str, int | None], costs: dict[str, int], *, hidden=()) -> str:
    lines = []
    missing, short = [], []
    for name in dict.fromkeys((*balances, *hidden, *costs)):
        available = balances.get(name)
        label = name.capitalize()
        if available is None:
            status = "Not shown on this HUD" if name in hidden else "Unverified"
            lines.append(f"{label:<6}  {status}")
            if name in costs:
                missing.append(name)
            continue
        line = f"{label:<6}  {available:,}"
        if name in costs:
            difference = available - costs[name]
            if difference < 0:
                short.append(name)
                line += f"  (short by {-difference:,})"
            else:
                line += f"  ({difference:,} after cost)"
        lines.append(line)
    if short:
        lines.append("Insufficient resources for the entered cost.")
    elif costs and not missing:
        lines.append("The displayed balances cover the entered cost.")
    if missing:
        lines.append("Check the unread counters: " + ", ".join(missing) + ".")
    return "\n".join(lines)


def sample_game_window(grab, title, client, rois):
    frames = [grab(title, client, rois)]
    for _ in range(2):
        time.sleep(0.08)
        frames.append(grab(title, client, rois))
    return frames


def run(argv: list[str], runtime_config: dict, roi_config: dict) -> None:
    parser = argparse.ArgumentParser(prog="main.py advise", description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="saved image of the full game client area")
    source.add_argument("--window", action="store_true", help="sample the foreground game window on Windows")
    source.add_argument("--named-window", action="store_true", help="sample only the open game window, even when another app has focus")
    parser.add_argument("--watch", action="store_true", help="watch named-window readings alongside the captured resource bar")
    parser.add_argument("--need", action="append", default=[], type=resource_cost, metavar="RESOURCE=AMOUNT")
    parser.add_argument("--layout", choices=("auto", "configured"), default="auto",
                        help="detect the compact resource bar or use the configured resource rectangles")
    parser.add_argument("--diagnose", action="store_true", help="show OCR text and confidence for each sampled counter")
    args = parser.parse_args(argv)
    if args.watch and (not args.named_window or args.layout != "auto"):
        parser.error("--watch requires --named-window and the automatic resource bar layout.")
    costs = dict(args.need)
    if len(costs) != len(args.need):
        parser.error("Specify each required resource once.")
    game = runtime_config["system"]["target_game"]
    game_config = roi_config["games"].get(game, {})
    rois = game_config.get("rois", {})
    detect = args.layout == "auto" and "resource_bar" in game_config
    if args.watch and not detect:
        parser.error(f"No resource bar is configured for {game}.")
    if not detect and not all(f"{name}_counter" in rois for name in RESOURCES):
        parser.error(f"Resource bar coordinates are missing for {game}.")

    import cv2
    from perception.ocr_engine import ConfidenceGatedOCR
    from perception.preprocessor import preprocess_game_ui_crop
    from perception.window_capture import WindowCapture
    from perception.resource_bar import compact_counters, prepare_counter

    capture_rois = {"bar": game_config["resource_bar"]} if detect else rois
    if not args.image and runtime_config["system"]["operating_mode"] != "LIVE_ADVISORY_MODE":
        parser.error("Window readings require LIVE_ADVISORY_MODE.")

    def capture_frames():
        if args.image:
            frame = cv2.imread(str(args.image)) if args.image.is_file() else None
            if frame is None:
                parser.error(f"Could not read image: {args.image}")
            return [WindowCapture.slice_relative_rois(frame, capture_rois)]
        if args.named_window:
            client = WindowCapture.named_client(game)
            frames = sample_game_window(WindowCapture.grab_named_rois, game, client, capture_rois)
            if sum(any(crop.any() for crop in frame.values()) for frame in frames) >= 2:
                return frames
            # Some GPU-backed windows return black pixels through PrintWindow when occluded.
            try:
                return WindowCapture.sample_graphics_rois(game, client, capture_rois)
            except ImportError as exc:
                raise RuntimeError("Windows returned blank frames. Run setup.ps1 to install graphics capture.") from exc
        print(f'Focus "{game}" within 10 seconds and keep its resource bar visible.', flush=True)
        deadline = time.monotonic() + 10
        client = WindowCapture.foreground_client(game)
        while client is None and time.monotonic() < deadline:
            time.sleep(0.1)
            client = WindowCapture.foreground_client(game)
        if client is None:
            raise RuntimeError(f'Could not find the foreground window "{game}".')
        with WindowCapture() as capture:
            return sample_game_window(capture.grab_client_rois, game, client, capture_rois)

    gates = runtime_config["safety_gates"]
    reader = ConfidenceGatedOCR(
        use_gpu=runtime_config["hardware_budget"]["ocr_use_gpu"],
        verified_threshold=gates["ocr_verified_threshold"],
        uncertain_threshold=gates["ocr_uncertain_threshold"],
    )
    if reader.engine_name == "none":
        parser.exit(1, "Install an OCR backend before reading the resource bar.\n")
    required_votes = 1 if args.image else 2

    def snapshot():
        frames = capture_frames()
        bar = frames[-1].get("bar")
        if detect:
            frames = [compact_counters(frame["bar"]) if "bar" in frame else {} for frame in frames]
            if sum(bool(frame) for frame in frames) < required_votes:
                if args.watch:
                    return bar, {}, "Show the city resource bar to read food, wood and gems."
                raise RuntimeError("Could not identify the food, wood and gem icons. Show the city resource bar, "
                                   "or use --layout configured with rectangles calibrated for this HUD.")
        balances = read_balances(
            frames, reader, prepare_counter if detect else preprocess_game_ui_crop, required_votes,
            resources=COMPACT_RESOURCES if detect else RESOURCES, diagnose=args.diagnose,
        )
        return bar, balances, ""

    if args.watch:
        from live_companion import watch
        watch(game, snapshot, costs)
        return
    try:
        _, balances, _ = snapshot()
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{game} resource snapshot")
    print(budget_summary(balances, costs, hidden=("stone", "gold") if detect else ()))
