"""Signed, expiring, deal-bound human approval records.

An approval binds an approver identity to one exact deal fingerprint
(SHA-256 over canonical deal terms + scenario + buyer), with issue/expiry
timestamps on the simulator clock. When ``NEGOTIATION_APPROVAL_KEY`` is
configured, records must carry an HMAC-SHA256 signature; unsigned or
tampered records are refused. This mirrors the agentic SDLC toolkit's
approval pattern. It is not enterprise identity: a real deployment needs
SSO-backed approver identity and KMS-managed signing keys -- an
environment-variable key and a name string only prove possession of the
key, not who the approver is.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .models import ScenarioError, Terms

ENV_KEY = "NEGOTIATION_APPROVAL_KEY"
# Simulator clock epoch: approval timestamps are simulated market time so
# seeded runs stay deterministic. Production would use real time.
SIM_EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


def sim_time(minute: float = 0.0) -> datetime:
    return SIM_EPOCH + timedelta(minutes=minute)


def deal_fingerprint(scenario_name: str, buyer: str, terms: Terms,
                     effective_price: float, seller: str = "") -> str:
    canonical = json.dumps({
        "scenario": scenario_name, "buyer": buyer, "seller": seller,
        "price_per_unit": terms.price_per_unit,
        "effective_price_per_unit": effective_price,
        "quantity": terms.quantity,
        "delivery_window_hours": terms.delivery_window_hours,
        "payment_terms_days": terms.payment_terms_days,
    }, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class ApprovalRecord:
    approver: str
    fingerprint: str
    issued_at: str  # ISO 8601 UTC
    expires_at: str
    signature: str = ""
    algorithm: str = "none"  # none | hmac-sha256

    def to_dict(self) -> dict:
        return {"approver": self.approver, "fingerprint": self.fingerprint,
                "issued_at": self.issued_at, "expires_at": self.expires_at,
                "signature": self.signature, "algorithm": self.algorithm}

    @classmethod
    def from_dict(cls, data: dict) -> "ApprovalRecord":
        if not isinstance(data, dict):
            raise ScenarioError("approval record must be an object")
        try:
            return cls(approver=str(data["approver"]),
                       fingerprint=str(data["fingerprint"]),
                       issued_at=str(data["issued_at"]),
                       expires_at=str(data["expires_at"]),
                       signature=str(data.get("signature", "")),
                       algorithm=str(data.get("algorithm", "none")))
        except KeyError as exc:
            raise ScenarioError(f"approval record missing field {exc}") from exc


def _payload(record: ApprovalRecord) -> bytes:
    return json.dumps({
        "approver": record.approver, "fingerprint": record.fingerprint,
        "issued_at": record.issued_at, "expires_at": record.expires_at,
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _key(explicit: str | None) -> str:
    return explicit if explicit is not None else os.environ.get(ENV_KEY, "")


def issue_approval(approver: str, fingerprint: str, *,
                   issued_at: datetime | None = None,
                   ttl_hours: float = 24 * 7,
                   key: str | None = None) -> ApprovalRecord:
    if not approver.strip():
        raise ScenarioError("approver identity is required")
    if ttl_hours <= 0:
        raise ScenarioError("approval ttl must be positive")
    issued = issued_at or SIM_EPOCH
    record = ApprovalRecord(
        approver=approver, fingerprint=fingerprint,
        issued_at=issued.isoformat(),
        expires_at=(issued + timedelta(hours=ttl_hours)).isoformat())
    secret = _key(key)
    if secret:
        record.algorithm = "hmac-sha256"
        record.signature = hmac.new(
            secret.encode("utf-8"), _payload(record), hashlib.sha256).hexdigest()
    return record


def verify_approval(record: ApprovalRecord, fingerprint: str, *,
                    now: datetime | None = None,
                    key: str | None = None) -> str | None:
    """Return an error string if the approval is invalid, else None."""
    if record.fingerprint != fingerprint:
        return "approval was issued for a different deal"
    if not record.approver.strip():
        return "approval has no approver identity"
    try:
        issued = datetime.fromisoformat(record.issued_at)
        expires = datetime.fromisoformat(record.expires_at)
    except ValueError:
        return "approval timestamps are invalid"
    moment = now or SIM_EPOCH
    if moment < issued:
        return "approval is not yet valid"
    if moment > expires:
        return "approval has expired"
    secret = _key(key)
    if secret:
        if record.algorithm != "hmac-sha256" or not record.signature:
            return "unsigned approval refused (signing key is configured)"
        expected = hmac.new(secret.encode("utf-8"), _payload(record),
                            hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, record.signature):
            return "approval signature is invalid"
    elif record.algorithm == "hmac-sha256":
        return "signed approval cannot be verified without the signing key"
    return None


def load_approvals(path: str) -> list:
    """Load approval records from a JSON file (list or {approvals: [...]})."""
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        raise ScenarioError(f"approvals file not found: {path}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ScenarioError(f"approvals file is not valid JSON: {exc}") from exc
    if isinstance(data, dict):
        data = data.get("approvals", [])
    if not isinstance(data, list):
        raise ScenarioError("approvals file must contain a list of records")
    return [ApprovalRecord.from_dict(item) for item in data]
