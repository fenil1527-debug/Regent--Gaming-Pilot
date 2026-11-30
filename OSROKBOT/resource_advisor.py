"""Read-only resource budgeting from the Rise of Kingdoms HUD."""

import argparse
from collections import Counter
from pathlib import Path
import time

from schema.resource_amount import parse_resource_amount


RESOURCES = ("food", "wood", "stone", "gold")


def resource_cost(argument: str) -> tuple[str, int]:
    name, _, text = argument.partition("=")
    amount = parse_resource_amount(text)
    name = name.strip().lower()
    if name not in RESOURCES or amount is None or amount <= 0:
        raise argparse.ArgumentTypeError("Use a resource and positive amount, such as food=25K.")
    return name, amount


def read_balances(frames, reader, preprocess, required_votes: int) -> dict[str, int | None]:
    votes = {name: Counter() for name in RESOURCES}
    for crops in frames:
        for name in RESOURCES:
            key = f"{name}_counter"
            if key in crops:
                observation = reader.read_numeric_roi(key, preprocess(crops[key]))
                if observation.status == "VERIFIED" and observation.parsed_value is not None:
                    votes[name][observation.parsed_value] += 1
    balances = {}
    for name, counts in votes.items():
        winner = counts.most_common(1)
        balances[name] = winner[0][0] if winner and winner[0][1] >= required_votes else None
    return balances


def budget_summary(balances: dict[str, int | None], costs: dict[str, int]) -> str:
    lines = []
    missing, short = [], []
    for name in RESOURCES:
        available = balances[name]
        label = name.capitalize()
        if available is None:
            lines.append(f"{label:<6}  Unverified")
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


def run(argv: list[str], runtime_config: dict, roi_config: dict) -> None:
    parser = argparse.ArgumentParser(prog="main.py advise", description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="saved image of the full game client area")
    source.add_argument("--window", action="store_true", help="sample the foreground game window on Windows")
    parser.add_argument("--need", action="append", default=[], type=resource_cost, metavar="RESOURCE=AMOUNT")
    args = parser.parse_args(argv)
    costs = dict(args.need)
    if len(costs) != len(args.need):
        parser.error("Specify each required resource once.")
    game = runtime_config["system"]["target_game"]
    rois = roi_config["games"].get(game, {}).get("rois", {})
    if not all(f"{name}_counter" in rois for name in RESOURCES):
        parser.error(f"Resource bar coordinates are missing for {game}.")

    import cv2
    from perception.ocr_engine import ConfidenceGatedOCR
    from perception.preprocessor import preprocess_game_ui_crop
    from perception.window_capture import WindowCapture

    if args.image:
        frame = cv2.imread(str(args.image)) if args.image.is_file() else None
        if frame is None:
            parser.error(f"Could not read image: {args.image}")
        frames = [WindowCapture.slice_relative_rois(frame, rois)]
    else:
        if runtime_config["system"]["operating_mode"] != "LIVE_ADVISORY_MODE":
            parser.error("Window readings require LIVE_ADVISORY_MODE.")
        print(f'Focus "{game}" within 10 seconds and keep its resource bar visible.', flush=True)
        try:
            deadline = time.monotonic() + 10
            client = WindowCapture.foreground_client(game)
            while client is None and time.monotonic() < deadline:
                time.sleep(0.1)
                client = WindowCapture.foreground_client(game)
            if client is None:
                parser.exit(1, f'Could not find the foreground window "{game}".\n')
            with WindowCapture() as capture:
                frames = [capture.grab_client_rois(game, client, rois)]
                for _ in range(2):
                    time.sleep(0.08)
                    frames.append(capture.grab_client_rois(game, client, rois))
        except RuntimeError as exc:
            parser.exit(1, f"{exc}\n")

    gates = runtime_config["safety_gates"]
    reader = ConfidenceGatedOCR(
        use_gpu=runtime_config["hardware_budget"]["ocr_use_gpu"],
        verified_threshold=gates["ocr_verified_threshold"],
        uncertain_threshold=gates["ocr_uncertain_threshold"],
    )
    if reader.engine_name == "none":
        parser.exit(1, "Install an OCR backend before reading the resource bar.\n")
    balances = read_balances(frames, reader, preprocess_game_ui_crop, 1 if args.image else 2)
    print(f"{game} resource snapshot")
    print(budget_summary(balances, costs))
