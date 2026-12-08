from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import time
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(all(find_spec(x) for x in ("mss", "cv2")), "optional OCR dependencies")
class ReaderTests(unittest.TestCase):
    def test_concurrent_first_use_initializes_reader_once(self):
        from Classes.Actions import extract_text_action as module
        def build(*args, **kwargs):
            time.sleep(0.025)
            return object()
        backend = Mock()
        backend.Reader.side_effect = build
        with patch.multiple(module, _SHARED_OCR_READER=None, easyocr=backend, EASYOCR_AVAILABLE=True):
            with ThreadPoolExecutor(4) as pool:
                readers = list(pool.map(lambda _: module.get_shared_ocr_reader(), range(4)))
        backend.Reader.assert_called_once()
        self.assertTrue(all(r is readers[0] for r in readers))
