"""Phase 3, Layer 1 — deterministic detection (regex + validation).

Design principle: over-flag rather than under-flag. Checksums are used only to
*classify* digit strings (credit card vs. generic account number) — a long digit
string that fails Luhn is still flagged as ACCOUNT, never silently dropped.
This same module is reused by the pre-flight backstop (Phase 6).
"""
from __future__ import annotations

import re

from .spans import Span

EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
# Obfuscated: "ignacio.dm at halvorsenbaptiste dot com", "jane [at] acme [dot] co [dot] uk"
_AT = r"(?:\s*(?:\[at\]|\(at\)|\{at\})\s*|\s+(?:at|AT)\s+)"
_DOT = r"(?:\s*(?:\[dot\]|\(dot\)|\{dot\})\s*|\s+(?:dot|DOT)\s+)"
EMAIL_OBFUSCATED = re.compile(rf"\b[A-Za-z0-9._%+\-]+{_AT}[A-Za-z0-9\-]+(?:{_DOT}[A-Za-z0-9\-]+)+\b")
# Chat channels / handles: "#nj-core", "@jdoe" — internal identifiers, often codename-derived
CHANNEL = re.compile(r"(?<![\w&])#[a-z0-9][a-z0-9_\-]{2,}\b|(?<![\w.])@[A-Za-z0-9_]{3,}\b(?!\.)")
# Initials used as a name: "J.T.", "J.T", "A.B.C." (not common abbreviations)
INITIALS = re.compile(r"(?<![\w.])(?:[A-Z]\.){1,2}[A-Z]\.?(?![\w.])")
_NOT_INITIALS = {"U.S.", "U.S", "U.K.", "U.K", "E.U.", "E.U", "A.M.", "P.M.", "N.B.", "P.S.",
                 "D.C.", "U.N.", "I.E.", "E.G."}

# SSN: 123-45-6789 / 123 45 6789 / "SSN: 123456789"
SSN = re.compile(r"\b(\d{3})[- ](\d{2})[- ](\d{4})\b")
SSN_LABELED = re.compile(r"(?i)\b(?:ssn|social security(?: number| no\.?)?)\s*[:#]?\s*(\d{9})\b")

# North-American phones + international +CC forms
PHONE = re.compile(
    r"(?<![\w-])(?:\+?1[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]?\d{3}[\s.\-]?\d{4}(?:\s*(?:x|ext\.?)\s*\d{1,5})?(?![\w-])"
    r"|(?<![\w])\+\d{1,3}[\s.\-]?\d{1,4}(?:[\s.\-]?\d{2,4}){2,4}(?![\w-])"
)

# Candidate card numbers: 13–19 digits, optionally grouped by spaces/dashes
CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")

# Account / routing / IBAN / labeled IDs
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,4})?\b")
ACCOUNT_LABELED = re.compile(
    r"(?i)\b(?:acct|account|routing|aba|iban|swift|member|policy|customer|client|invoice|"
    r"employee|patient|tax|ein|tin|passport|license|licence)"
    r"(?:\s*(?:no\.?|number|num|#|id))?\s*[:#]?\s*([A-Z0-9][A-Z0-9\-]{4,})"
)
LONG_DIGITS = re.compile(r"(?<![\d.])\d{6,}(?![\d.])")

# Street addresses: "1234 Main Street", "55 W. Oak Ave, Suite 300"
_STREET_SUFFIX = (
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|"
    r"Place|Pl|Parkway|Pkwy|Circle|Cir|Terrace|Ter|Highway|Hwy|Square|Sq|Trail|Trl)\.?"
)
ADDRESS = re.compile(
    r"\b\d{1,6}\s+(?:[NSEW]\.?\s+)?(?:[A-Z][A-Za-z0-9'\-]*\.?\s+){1,4}" + _STREET_SUFFIX +
    r"(?:,?\s+(?:Suite|Ste|Apt|Unit|#)\.?\s*[A-Za-z0-9\-]+)?"
    r"(?:,\s*[A-Z][A-Za-z .]+,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?)?"
)
# City may wrap onto the next line in PDF tables: "San\nFrancisco, CA 94111"
CITY_STATE_ZIP = re.compile(r"\b[A-Z][A-Za-z .]*(?:\n[A-Z][A-Za-z .]*)?,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?\b")
PO_BOX = re.compile(r"(?i)\bP\.?\s?O\.?\s+Box\s+\d+\b")

# Strings that look like our own placeholders (spoofing / pre-existing) — flagged.
PLACEHOLDER_LIKE = re.compile(r"\[[A-Z_]+_\d+\]")


def luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def ssn_plausible(area: str, group: str, serial: str) -> bool:
    """SSA rules: area != 000/666/9xx, group != 00, serial != 0000."""
    return not (area in ("000", "666") or area.startswith("9") or group == "00" or serial == "0000")


def detect(text: str) -> list[Span]:
    spans: list[Span] = []

    def add(s: int, e: int, typ: str):
        spans.append(Span(s, e, typ, text[s:e], "rules"))

    for m in EMAIL.finditer(text):
        add(m.start(), m.end(), "EMAIL")

    for m in SSN.finditer(text):
        # Over-flag: implausible SSNs in SSN format still get hidden (as ACCOUNT).
        add(m.start(), m.end(), "SSN" if ssn_plausible(*m.groups()) else "ACCOUNT")
    for m in SSN_LABELED.finditer(text):
        add(m.start(1), m.end(1), "SSN")

    for m in CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19:
            add(m.start(), m.end(), "CREDIT_CARD" if luhn_ok(digits) else "ACCOUNT")

    for m in PHONE.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 10 <= len(digits) <= 15:
            add(m.start(), m.end(), "PHONE")

    for m in IBAN.finditer(text):
        add(m.start(), m.end(), "ACCOUNT")
    for m in ACCOUNT_LABELED.finditer(text):
        val = m.group(1)
        if any(c.isdigit() for c in val):  # avoid "Account Manager"
            add(m.start(1), m.end(1), "ACCOUNT")
    for m in LONG_DIGITS.finditer(text):
        add(m.start(), m.end(), "ACCOUNT")

    for rx in (ADDRESS, PO_BOX):
        for m in rx.finditer(text):
            add(m.start(), m.end(), "ADDRESS")
    for m in CITY_STATE_ZIP.finditer(text):
        add(m.start(), m.end(), "ADDRESS")

    for m in EMAIL_OBFUSCATED.finditer(text):
        add(m.start(), m.end(), "EMAIL")
    for m in CHANNEL.finditer(text):
        add(m.start(), m.end(), "OTHER")
    for m in INITIALS.finditer(text):
        if m.group().upper() not in _NOT_INITIALS:
            add(m.start(), m.end(), "PERSON")

    for m in PLACEHOLDER_LIKE.finditer(text):
        add(m.start(), m.end(), "OTHER")

    return spans
