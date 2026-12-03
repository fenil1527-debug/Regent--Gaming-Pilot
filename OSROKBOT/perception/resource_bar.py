"""Locate the compact Rise of Kingdoms resource bar by its corn, log and gem icons."""

import cv2
import numpy as np


def compact_counters(bar: np.ndarray) -> dict[str, np.ndarray]:
    """Return text-only crops when all three landmarks match in the expected row."""
    if bar.size == 0:
        return {}
    hue, sat, val = cv2.split(cv2.cvtColor(bar, cv2.COLOR_BGR2HSV))
    red = ((hue < 5) | (hue > 170)) & (sat > 125) & (val > 145)
    green = (hue >= 32) & (hue <= 85) & (sat > 100)
    yellow = (hue >= 17) & (hue <= 32) & (sat > 100) & (val > 175)
    orange = (hue >= 5) & (hue <= 20) & (sat > 100) & (val > 140)
    height, width = hue.shape
    _, _, components, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8))
    for x, y, w, h, pixels in components[1:]:
        if h < 8 or not 0.6 <= w / h <= 1.35 or pixels < 0.15 * w * h:
            continue
        gx, cy = x + w / 2, y + h / 2
        # The gem is the rightmost slot. Backplates and icons scale together.
        pitch = (width - gx) / 0.91
        if not 3.3 * w <= pitch <= 4.6 * w or y > h or h > height * 0.9:
            continue
        food_x, wood_x = gx - 2 * pitch, gx - pitch
        if food_x - w / 2 < 0:
            continue
        food = np.s_[y:y + h, round(food_x - w / 2):round(food_x + w / 2)]
        wood = np.s_[y:y + h, round(wood_x - w / 2):round(wood_x + w / 2)]
        if green[food].mean() < 0.18 or yellow[food].mean() < 0.12 or orange[wood].mean() < 0.30:
            continue
        top, bottom = max(0, round(cy - 0.40 * h)), min(height, round(cy + 0.40 * h))
        return {
            f"{name}_counter": bar[top:bottom, round(center + 0.16 * pitch):round(center + 0.78 * pitch)].copy()
            for name, center in (("food", food_x), ("wood", wood_x), ("gems", gx))
        }
    return {}


def prepare_counter(crop: np.ndarray) -> np.ndarray:
    """Keep anti-aliased decimal points and suffixes against a white OCR margin."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scale = min(6.0, max(1.0, 60 / gray.shape[0]))
    enlarged = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    inverted = 255 - cv2.normalize(enlarged, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.copyMakeBorder(inverted, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
