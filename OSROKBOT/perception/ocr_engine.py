# gaming-agent-lab/OSROKBOT/perception/ocr_engine.py
import os
import shutil
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Dict, Any, List
import numpy as np
import cv2

from schema.resource_amount import parse_resource_amount

# Check for EasyOCR availability
try:
    import easyocr  # type: ignore
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

# Check for PyTesseract availability as a robust fallback
try:
    import pytesseract  # type: ignore
    # Configure well-known default path on Windows if present
    _win_tess = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.name == "nt" and Path(_win_tess).is_file():
        pytesseract.pytesseract.tesseract_cmd = _win_tess
    PYTESSERACT_AVAILABLE = True
except ImportError:
    PYTESSERACT_AVAILABLE = False


@dataclass
class ObservationResult:
    roi_name: str
    raw_text: str
    parsed_value: Optional[int]
    confidence: float
    status: str  # "VERIFIED", "UNCERTAIN", or "UNKNOWN"
    timestamp: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ConfidenceGatedOCR:
    """
    Confidence-gated OCR Engine enforcing Unknown != 0 and Observation Uncertainty.
    Supports EasyOCR with automatic GPU/CPU fallback, and PyTesseract fallback if EasyOCR
    is not installed.
    """

    def __init__(
        self,
        use_gpu: bool = True,
        verified_threshold: float = 0.90,
        uncertain_threshold: float = 0.60,
    ):
        self.verified_threshold = verified_threshold
        self.uncertain_threshold = uncertain_threshold
        self.use_gpu = use_gpu
        self.engine_name = "none"
        self.reader = None

        if EASYOCR_AVAILABLE:
            try:
                # Attempt initialization with requested GPU setting
                self.reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
                self.engine_name = "easyocr"
            except Exception as exc:
                # Fallback to CPU if GPU/CUDA initialization fails
                print(f"[OCR] EasyOCR GPU initialization failed ({exc}). Falling back to CPU...")
                try:
                    self.reader = easyocr.Reader(["en"], gpu=False, verbose=False)
                    self.engine_name = "easyocr_cpu"
                except Exception as inner_exc:
                    print(f"[OCR] EasyOCR CPU initialization also failed: {inner_exc}")
                    self.reader = None

        if self.reader is None:
            if PYTESSERACT_AVAILABLE and shutil.which(pytesseract.pytesseract.tesseract_cmd):
                self.engine_name = "pytesseract"
                print("[OCR] Using PyTesseract engine.")
            else:
                print("[WARN] Install EasyOCR or install both PyTesseract and the Tesseract executable.")

    _parse_game_number = staticmethod(parse_resource_amount)

    def _read_with_easyocr(
        self, image: np.ndarray
    ) -> List[tuple]:
        """
        Prepares image buffer and executes EasyOCR reader.readtext.
        CRAFT detector requires 3-channel (RGB) images to reliably detect text boxes.
        """
        if image is None or image.size == 0:
            return []

        # Convert 1-channel binary/gray image to 3-channel RGB for EasyOCR CRAFT model
        if len(image.shape) == 2:
            rgb_img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif len(image.shape) == 3 and image.shape[2] == 4:
            rgb_img = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        elif len(image.shape) == 3 and image.shape[2] == 3:
            rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb_img = image

        try:
            results = self.reader.readtext(
                rgb_img,
                allowlist="0123456789.,KMBkmb",
                detail=1,
            )
            # Sort detected boxes left-to-right by horizontal coordinate
            results.sort(key=lambda item: item[0][0][0] if (item and len(item) > 0 and len(item[0]) > 0) else 0)
            return results
        except Exception as exc:
            print(f"[OCR] EasyOCR read error: {exc}")
            return []

    def _read_with_pytesseract(
        self, image: np.ndarray
    ) -> List[tuple]:
        """Fallback OCR using PyTesseract image_to_data."""
        if image is None or image.size == 0:
            return []

        config = "--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789.,KMBkmb"
        try:
            data = pytesseract.image_to_data(
                image,
                output_type=pytesseract.Output.DICT,
                config=config,
            )
        except Exception as exc:
            print(f"[OCR] PyTesseract read error: {exc}")
            return []

        results = []
        n_boxes = len(data.get("text", []))
        for i in range(n_boxes):
            word = data["text"][i].strip()
            if word:
                try:
                    conf = float(data["conf"][i])
                except (ValueError, TypeError, IndexError, KeyError):
                    conf = 0.0
                # Normalize tesseract confidence [0..100] to [0.0..1.0] to match EasyOCR
                norm_conf = conf / 100.0
                results.append((None, word, norm_conf))

        return results

    def read_numeric_roi(
        self, roi_name: str, processed_image: np.ndarray
    ) -> ObservationResult:
        """
        Enforces Part 12 (Unknown != 0) and Part 18 (Observation Uncertainty).
        """
        now = time.time()

        if processed_image is None or processed_image.size == 0:
            return ObservationResult(
                roi_name=roi_name,
                raw_text="",
                parsed_value=None,
                confidence=0.0,
                status="UNKNOWN",
                timestamp=now,
            )

        # 1. Query the active OCR engine
        if self.engine_name.startswith("easyocr") and self.reader is not None:
            results = self._read_with_easyocr(processed_image)
        elif self.engine_name == "pytesseract":
            results = self._read_with_pytesseract(processed_image)
        else:
            results = []

        # Case 1: Nothing detected -> Strictly return UNKNOWN and None (never 0)
        if not results:
            return ObservationResult(
                roi_name=roi_name,
                raw_text="",
                parsed_value=None,
                confidence=0.0,
                status="UNKNOWN",
                timestamp=now,
            )

        # Every token contributes digits or a multiplier to the final amount.
        try:
            combined_text = "".join(str(item[1]).strip() for item in results)
            confidences = [float(item[2]) for item in results]
        except (IndexError, TypeError, ValueError):
            return ObservationResult(roi_name, "", None, 0.0, "UNKNOWN", now)
        confidence = min(confidences) if all(0 <= c <= 1 for c in confidences) else 0.0

        parsed_val = self._parse_game_number(combined_text)

        # If text couldn't be parsed as a valid number, mark as UNKNOWN
        if parsed_val is None:
            return ObservationResult(
                roi_name=roi_name,
                raw_text=combined_text,
                parsed_value=None,
                confidence=round(confidence, 4),
                status="UNKNOWN",
                timestamp=now,
            )

        # Gate by confidence thresholds (Flaw-10 resolution)
        if confidence >= self.verified_threshold:
            status = "VERIFIED"
        elif confidence >= self.uncertain_threshold:
            status = "UNCERTAIN"
        else:
            # Below threshold is rejected as UNKNOWN so bad reads don't corrupt state
            return ObservationResult(
                roi_name=roi_name,
                raw_text=combined_text,
                parsed_value=None,
                confidence=round(confidence, 4),
                status="UNKNOWN",
                timestamp=now,
            )

        return ObservationResult(
            roi_name=roi_name,
            raw_text=combined_text,
            parsed_value=parsed_val if status == "VERIFIED" else None,
            confidence=round(confidence, 4),
            status=status,
            timestamp=now,
        )
