"""Phases 4 & 7 — consistent placeholders, sanitize, rehydrate, hallucination check.

The Vault is the real-value ⇄ placeholder lookup table. It lives in process
memory only (Streamlit session state). It is never serialized, logged or sent.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .spans import Span

PLACEHOLDER_RX = re.compile(r"\[([A-Z][A-Z_]*?)_(\d+)\]")
# Loose forms a cloud model might mangle a placeholder into: "[Person_1]", "PERSON_1",
# "[PERSON 1]", "[PERSON-1]", "Person 1" (only when the TYPE is one of ours).
LOOSE_RX = re.compile(r"\[?\b([A-Za-z_]+?)[ _\-](\d+)\b\]?")

_TITLES = {"mr", "mrs", "ms", "mx", "dr", "prof", "sir", "madam"}
NAME_TYPES = ("COMPANY", "PERSON", "OTHER")   # proper-noun types detectors confuse
_CODENAME_PREFIX = {"project", "operation", "codename", "code-name", "initiative"}
# Name tokens that are also months: "April May" must not turn "expand in May" into a person.
_MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december"}
_DATE_CONTEXT = re.compile(r"(?i)(?:\b(?:in|on|by|since|until|till|from|to|of|early|mid|late|"
                           r"last|next|this|during|before|after)\s+|\d\s*)$")
# Name tokens: Unicode letters, so "Zoë" and "Ångström-Okafor" work (ASCII [A-Za-z] split them).
_NAME_TOKEN = re.compile(r"[^\W\d_][\w'’\-]*")
_CORP_WORDS = {
    "inc", "llc", "ltd", "corp", "corporation", "company", "co", "group", "holdings",
    "partners", "llp", "plc", "the", "and", "of", "&",
}


def normalize(typ: str, value: str) -> str:
    v = re.sub(r"\s+", " ", value).strip()
    if typ in ("PHONE", "SSN", "CREDIT_CARD"):
        return re.sub(r"\D", "", v)
    v = re.sub(r"['’]s$", "", v)                      # possessive: "Thibodeaux's" → "Thibodeaux"
    if typ == "PERSON":
        v = re.sub(r"(?i)^(?:mr|mrs|ms|mx|dr|prof)\.?\s+", "", v)
    if typ == "COMPANY":
        v = re.sub(r"(?i)[,\s]+(?:inc|llc|ltd|corp|co)\.?$", "", v)
    return v.casefold().rstrip(".")


@dataclass
class Vault:
    by_key: dict[tuple[str, str], str] = field(default_factory=dict)   # (type, norm) -> placeholder
    originals: dict[str, str] = field(default_factory=dict)            # placeholder -> first-seen original
    counters: dict[str, int] = field(default_factory=dict)
    aliases: dict[tuple[str, str], str] = field(default_factory=dict)  # (type, norm alias) -> placeholder

    def placeholder_for(self, typ: str, value: str) -> str:
        key = (typ, normalize(typ, value))
        if key in self.by_key:
            return self.by_key[key]
        if key in self.aliases:
            return self.aliases[key]
        # Detectors disagree on types for proper nouns (spaCy may call "Copperleaf" a PERSON
        # while the LLM says COMPANY). Same name ⇒ same placeholder, whichever type won first,
        # otherwise Claude sees one party as two.
        if typ in NAME_TYPES:
            for other in NAME_TYPES:
                k2 = (other, normalize(other, value))
                if k2 in self.by_key:
                    return self.by_key[k2]
                if k2 in self.aliases:
                    return self.aliases[k2]
        n = self.counters.get(typ, 0) + 1
        self.counters[typ] = n
        ph = f"[{typ}_{n}]"
        self.by_key[key] = ph
        self.originals[ph] = value
        return ph

    alias_surfaces: set[str] = field(default_factory=set)               # exact-case alias tokens

    def add_alias(self, typ: str, alias: str, placeholder: str, preflight: bool = True) -> None:
        """preflight=False: map the alias but don't make the pre-flight check block on every
        occurrence of it (used for month-name tokens, which legitimately appear as dates)."""
        key = (typ, normalize(typ, alias))
        if key not in self.by_key:
            self.aliases.setdefault(key, placeholder)
            if preflight:
                self.alias_surfaces.add(alias)

    def known(self, placeholder: str) -> bool:
        return placeholder in self.originals

    def all_original_values(self) -> set[str]:
        """Full original values (checked case-insensitively by pre-flight)."""
        return set(self.originals.values())

    def type_counts(self) -> dict[str, int]:
        return dict(self.counters)


def expand_variants(spans: list[Span], text: str, vault: Vault) -> list[Span]:
    """Plan amendment #2: flag surname / first-name / short company name occurrences
    of multi-token PERSON and COMPANY entities, mapped to the same placeholder."""
    covered = [(s.start, s.end) for s in spans]
    extra: list[Span] = []
    for s in spans:
        tokens = [re.sub(r"['’]s$", "", t) for t in _NAME_TOKEN.findall(s.text)]
        is_codename = s.type == "OTHER" and tokens and tokens[0].lower() in _CODENAME_PREFIX
        if s.type not in ("PERSON", "COMPANY") and not is_codename:
            continue
        if len(normalize(s.type, s.text).split()) < 2:
            continue          # single names make no aliases (and must not claim a number early)
        ph = vault.placeholder_for(s.type, s.text)
        stop = _TITLES if s.type == "PERSON" else _CORP_WORDS | _TITLES | _CODENAME_PREFIX
        cands = [t for t in tokens if t.lower() not in stop and len(t) >= 3 and t[0].isupper()]
        if s.type == "PERSON" and len(cands) >= 2:
            # initials map to the same person: "Jonathan Thibodeaux" ⇒ "J.T." / "JT" / "J.T"
            i1, i2 = cands[0][0], cands[-1][0]
            for form in (f"{i1}.{i2}.", f"{i1}.{i2}", f"{i1}{i2}"):
                vault.add_alias("PERSON", form, ph, preflight=False)
        if s.source == "rare":
            # found only by the rare-word backstop: spread only its uncommon words
            # ("Luhn-Valid Test" must not turn every "Test" into a person)
            from .detect_llm import _zipf
            cands = [c for c in cands if _zipf(c) < 4.0]
        if not cands or (len(cands) < 2 and s.type == "PERSON" and s.source != "rare"):
            continue
        if s.type == "COMPANY":
            # "Castlerock Freight": only alias the distinctive first word, not "Freight" — and not
            # at all if that word is common English ("Pacific Commercial Bank" must not turn
            # "Pacific Northwest" into the bank).
            from .detect_llm import _zipf
            cands = [c for c in cands[:1] if _zipf(c) < 4.0]
        for tok in cands:
            is_month = tok.lower() in _MONTHS
            vault.add_alias(s.type, tok, ph, preflight=not is_month)
            for m in re.finditer(rf"(?<!\w){re.escape(tok)}(?!\w)", text):
                if any(a <= m.start() < b for a, b in covered):
                    continue
                if is_month and (_DATE_CONTEXT.search(text[max(0, m.start() - 12):m.start()])
                                 or re.match(r"\s*\d", text[m.end():m.end() + 3])):
                    continue          # "in May", "May 5" — a date, not April May
                extra.append(Span(m.start(), m.end(), s.type, m.group(), "variant"))
                covered.append((m.start(), m.end()))
    return extra


def sanitize(text: str, spans: list[Span], vault: Vault) -> tuple[str, list[tuple[Span, str, int, int]]]:
    """Replace spans with placeholders. Returns sanitized text and a list of
    (span, placeholder, out_start, out_end) for highlighting."""
    out, mapping, pos = [], [], 0
    olen = 0
    last_ph = None
    for s in sorted(spans, key=lambda x: x.start):
        if s.start < pos:
            continue
        chunk = text[pos:s.start]
        ph = vault.placeholder_for(s.type, s.text)
        if ph == last_ph and not chunk.strip():
            # one name wrapped across lines ("Marcus\nChen") → emit the placeholder once,
            # not "[PERSON_2]\n[PERSON_2]"
            pos = s.end
            continue
        out.append(chunk)
        olen += len(chunk)
        last_ph = ph
        mapping.append((s, ph, olen, olen + len(ph)))
        out.append(ph)
        olen += len(ph)
        pos = s.end
    out.append(text[pos:])
    return "".join(out), mapping


@dataclass
class RehydrateResult:
    text: str
    restored: dict[str, int]          # placeholder -> times restored
    unknown: list[str]                # well-formed placeholders not in vault (invented)
    altered: list[str]                # mangled forms of known placeholders
    missing: list[str]                # placeholders sent but absent from the response (info only)


def rehydrate(response: str, vault: Vault, sent_placeholders: set[str] | None = None) -> RehydrateResult:
    restored: dict[str, int] = {}
    unknown: list[str] = []

    def sub(m: re.Match) -> str:
        ph = m.group(0)
        if vault.known(ph):
            restored[ph] = restored.get(ph, 0) + 1
            return vault.originals[ph]
        unknown.append(ph)
        return f"⚠{ph}⚠"   # never guess — leave visibly flagged

    text = PLACEHOLDER_RX.sub(sub, response)

    # Altered placeholders: scan the RAW response (exact placeholders masked out), not the
    # rehydrated text — otherwise restored values like "account 4471…" look like "[ACCOUNT_n]".
    # Only count forms that look machine-made: bracketed, underscored, or an ALL-CAPS type.
    our_types = {p[1:].rsplit("_", 1)[0] for p in vault.originals}
    masked = PLACEHOLDER_RX.sub(" ", response)
    altered = []
    for m in LOOSE_RX.finditer(masked):
        frag, typ = m.group(0), m.group(1)
        looks_made = "[" in frag or "]" in frag or "_" in frag or typ.isupper()
        if typ.upper() in our_types and looks_made:
            altered.append(frag)

    missing = sorted((sent_placeholders or set()) - set(restored))
    return RehydrateResult(text, restored, sorted(set(unknown)), sorted(set(altered)), missing)
