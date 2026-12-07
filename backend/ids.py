"""Prefixed ULID-like IDs (`ses_`, `prd_`, `jst_`, `dec_`, `act_`, `rsp_`), same shape as
frontend/src/lib/ids.ts."""
from __future__ import annotations

import secrets
import time
from datetime import datetime, timezone

_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def new_id(prefix: str) -> str:
    t = int(time.time() * 1000)
    head = ""
    for _ in range(10):
        head = _ALPHABET[t % 32] + head
        t //= 32
    tail = "".join(secrets.choice(_ALPHABET) for _ in range(16))
    return f"{prefix}_{head}{tail}"


def iso(ts: float) -> str:
    """Wall-clock seconds -> ISO 8601 UTC with milliseconds, e.g. 2026-11-09T15:04:05.120Z."""
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
