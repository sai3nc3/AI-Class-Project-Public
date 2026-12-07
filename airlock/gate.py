"""Phase 5 — strict gatekeeping.

The cloud client refuses to make any network call unless it is handed an
ApprovalToken that (a) was issued by an explicit user "Approve & Send" click,
(b) is bound to the SHA-256 of the *exact* payload + task being sent, and
(c) has not been used before. Editing anything after approval invalidates it.
"""
from __future__ import annotations

import hashlib
import secrets
import time
from dataclasses import dataclass


class GateError(PermissionError):
    pass


def digest(payload: str, task: str) -> str:
    return hashlib.sha256(f"{task}\x00{payload}".encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ApprovalToken:
    nonce: str
    digest: str
    issued_at: float


_used: set[str] = set()


def approve(payload: str, task: str) -> ApprovalToken:
    """Call ONLY from the UI's explicit Approve & Send handler."""
    return ApprovalToken(secrets.token_hex(16), digest(payload, task), time.time())


def verify(token: ApprovalToken | None, payload: str, task: str, max_age_s: float = 600) -> None:
    if token is None:
        raise GateError("No user approval — cloud call blocked.")
    if token.nonce in _used:
        raise GateError("Approval token already used — approve again.")
    if token.digest != digest(payload, task):
        raise GateError("Payload changed after approval — approve again.")
    if time.time() - token.issued_at > max_age_s:
        raise GateError("Approval expired — approve again.")
    _used.add(token.nonce)
