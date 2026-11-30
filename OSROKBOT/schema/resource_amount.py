"""Parse the numeric counters displayed in the resource bar."""

import re


def parse_resource_amount(text: object) -> int | None:
    if not isinstance(text, str):
        return None
    token = text.strip().upper().replace(" ", "")
    if not token or len(token) > 32:
        return None
    suffix = token[-1]
    scale = {"K": 3, "M": 6, "B": 9}.get(suffix, 0)
    if scale:
        token = token[:-1]
    if re.fullmatch(r"[0-9]+,[0-9]{1,2}", token):
        token = token.replace(",", ".")
    elif "," in token:
        if not re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?", token):
            return None
        token = token.replace(",", "")

    match = re.fullmatch(r"([0-9]+)(?:\.([0-9]*))?", token)
    if match is None:
        return None
    fraction = (match[2] or "").rstrip("0")
    if len(fraction) > scale:
        return None
    return int(match[1] + fraction.ljust(scale, "0"))
