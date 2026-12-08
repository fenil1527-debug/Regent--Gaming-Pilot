"""Encode bounded, independently parseable legacy JSONL records."""
import json


def encode_event(record):
    def encode(fields):
        return json.dumps(fields, separators=(",", ":"), default=str)

    line = encode(record)
    if len(line) <= 1000:
        return line
    compact = dict(record, details={"_truncated": True})
    line = encode(compact)
    if len(line) <= 1000:
        return line
    # ASCII-escaped JSON uses at most 12 bytes per Unicode code point.
    return encode({key: value[:8] if isinstance(value, str) else value
                   for key, value in compact.items()})
