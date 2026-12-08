import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec("cv2"), "optional OCR dependencies")
class NumericTokenTests(unittest.TestCase):
    def test_partial_confidence_cannot_verify_a_balance(self):
        import numpy as np
        from perception import ocr_engine as module
        reader = module.ConfidenceGatedOCR.__new__(module.ConfidenceGatedOCR)
        reader.engine_name = "pytesseract"
        reader.verified_threshold, reader.uncertain_threshold = 0.90, 0.60
        backend = Mock()
        for invalid in (0, None, "bad", -1):
            backend.image_to_data.return_value = {"text": ["12", "K"], "conf": [98, invalid]}
            with self.subTest(invalid=invalid), patch.object(module, "pytesseract", backend, create=True):
                result = reader.read_numeric_roi("wood", np.zeros((5, 5)))
                self.assertEqual(result.status, "UNKNOWN")
                self.assertIsNone(result.parsed_value)
