"""Phase 6 — pre-flight backstop.

Immediately before transmission, re-run Layer 1 on the exact outgoing payload
(sanitized document + task instruction). Also check that no original value in
the vault survived. Anything that isn't one of our own placeholders or an
explicit user allowlist entry ⇒ hard block.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import detect_rules
from .placeholders import Vault


@dataclass
class PreflightResult:
    ok: bool
    findings: list[str] = field(default_factory=list)


def check(payload: str, task: str, vault: Vault, allowlist: set[str] | None = None) -> PreflightResult:
    allow = {a.casefold().strip() for a in (allowlist or set())}
    findings: list[str] = []

    for label, text in (("document", payload), ("task", task)):
        # Where the user's deliberately released phrases sit in this text. A hit *inside* one
        # ("Dana" within an unredacted "Dana Whitfield") is part of that decision, not a leak.
        released = [(m.start(), m.end()) for a in allow if len(a) >= 2
                    for m in re.finditer(rf"(?<!\w){re.escape(a)}(?!\w)", text, re.IGNORECASE)]

        def inside(s: int, e: int) -> bool:
            return any(a <= s and e <= b for a, b in released)

        for s in detect_rules.detect(text):
            if vault.known(s.text):          # our own placeholder
                continue
            if s.text.casefold().strip() in allow or inside(s.start, s.end):
                continue
            findings.append(f"{s.type} pattern in {label}: “{_mask(s.text)}”")

        low = text.casefold()
        for val in vault.all_original_values():
            v = val.casefold().strip()
            if len(v) < 3 or v in allow:
                continue
            if any(not inside(m.start(), m.end())
                   for m in re.finditer(rf"(?<!\w){re.escape(v)}(?!\w)", low)):
                findings.append(f"Original sensitive value still present in {label}: “{_mask(val)}”")
        # Name fragments ("Whitfield") are proper nouns: match case-sensitively so the
        # common word "freight" doesn't trip on an alias "Freight".
        for alias in vault.alias_surfaces:
            if alias.casefold() in allow:
                continue
            if any(not inside(m.start(), m.end())
                   for m in re.finditer(rf"(?<!\w){re.escape(alias)}(?!\w)", text)):
                findings.append(f"Name fragment still present in {label}: “{_mask(alias)}”")

    return PreflightResult(ok=not findings, findings=sorted(set(findings)))


def _mask(s: str) -> str:
    """Show the user enough to find it, without echoing the full secret."""
    s = s.strip()
    if len(s) <= 4:
        return "*" * len(s)
    return s[:2] + "*" * (len(s) - 4) + s[-2:]
