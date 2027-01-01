"""Append-only, hash-chained audit log (public terms only).

Each entry carries ``prev_hash`` and ``entry_hash`` (SHA-256 over the
canonical JSON of the entry plus the previous hash), so tampering,
reordering, or deletion breaks verification. Entries contain public
terms and generic categories only -- never private constraint values.
The chain proves internal consistency of an exported log; anchoring the
head hash somewhere trusted (a signed checkpoint, a transparency log)
is what would make it evidence against a malicious operator.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .models import ScenarioError

GENESIS_HASH = "0" * 64


def _entry_hash(entry: dict) -> str:
    payload = {k: v for k, v in entry.items() if k != "entry_hash"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self):
        self.entries: list = []
        self._prev = GENESIS_HASH

    @property
    def head_hash(self) -> str:
        return self._prev

    def append(self, event_type: str, *, round_no: int, minute: float,
               actor: str, action: str, terms: dict | None = None,
               note: str = "", extra: dict | None = None) -> dict:
        entry = {"seq": len(self.entries), "type": event_type,
                 "round": round_no, "minute": minute, "actor": actor,
                 "action": action, "prev_hash": self._prev}
        if terms is not None:
            entry["terms"] = terms
        if note:
            entry["note"] = note
        if extra:
            entry.update(extra)
        entry["entry_hash"] = _entry_hash(entry)
        self.entries.append(entry)
        self._prev = entry["entry_hash"]
        return entry

    def to_jsonl(self) -> str:
        return "".join(json.dumps(e, sort_keys=True) + "\n" for e in self.entries)

    def write(self, path: str) -> None:
        Path(path).write_text(self.to_jsonl(), encoding="utf-8")


def verify_entries(entries: list) -> str | None:
    """Return an error string if the chain is broken, else None."""
    prev = GENESIS_HASH
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            return f"entry {index}: not an object"
        if entry.get("seq") != index:
            return f"entry {index}: sequence gap or reordering"
        if entry.get("prev_hash") != prev:
            return f"entry {index}: prev_hash does not match previous entry"
        if entry.get("entry_hash") != _entry_hash(entry):
            return f"entry {index}: entry_hash mismatch (tampered)"
        prev = entry["entry_hash"]
    return None


def load_and_verify(path: str) -> tuple:
    """Return (entries, error). Clean input errors raise ScenarioError."""
    p = Path(path)
    if not p.exists():
        raise ScenarioError(f"audit log not found: {path}")
    entries = []
    for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ScenarioError(f"audit log line {line_no} is not valid JSON: {exc}") from exc
    return entries, verify_entries(entries)
