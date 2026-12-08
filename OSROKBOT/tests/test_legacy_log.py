import json
import unittest
from Classes.compact_log import encode_event


class CompactLogTests(unittest.TestCase):
    def test_large_unicode_record_remains_valid_json(self):
        record = dict(ts=1, mode="SIM_MODE", op_state="RUNNING", outcome="ok",
                      action_type="Action", name="😀"*300, action_id="😀"*300,
                      details={"text": "x"*4000})
        line = encode_event(record)
        self.assertLessEqual(len(line.encode()) + 2, 1024)
        self.assertTrue(json.loads(line)["details"]["_truncated"])
        self.assertEqual(json.loads(line)["outcome"], "ok")
