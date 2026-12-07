"""Phase 3 — merge & deduplicate Layer 1 + Layer 2 spans.

Overlapping spans are coalesced into one span covering their union (over-flag).
Type of the merged span: structured Layer-1 type wins, then the type of the
longest contributing span.
"""
from __future__ import annotations

import re

from .spans import STRUCTURED, Span

_PRIORITY = {"rules": 0, "user": 0, "llm": 1, "ner": 2, "heuristic": 3, "rare": 3, "variant": 4}

# Words that NER/LLM sometimes return that are never sensitive on their own.
_STOP = {
    "the", "a", "an", "we", "i", "you", "our", "us", "they", "he", "she", "it", "inc", "llc",
    "company", "client", "customer", "ceo", "ssn", "email", "phone", "address", "cfo", "cto", "team", "board", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday",
    # document headings spaCy likes to tag as PERSON/ORG
    "summary", "background", "attendees", "decisions", "agenda", "notes", "subject", "re",
    "action items", "next steps", "overview", "introduction", "conclusion", "scope", "fees",
    "term", "contacts", "signed", "confidential", "memo", "minutes", "direct", "cell", "mobile",
    # generic business words / acronyms NER tags as ORG/PERSON
    "backup", "logistics", "operations", "finance", "legal", "procurement", "treasury",
    "ein", "tin", "pin", "exp", "exp.", "iban", "ssn", "luhn", "loi", "nda", "gc", "hr", "coo", "kpi", "d&o", "llc", "board",
}


def _split_lines(spans: list[Span], text: str) -> list[Span]:
    """A sensitive item never spans a line break. NER/heuristics sometimes glue a heading
    onto the entity ("Summary\\nCopperleaf Software Inc."), which corrupts aliases and
    swallows document structure — so split every span into per-line pieces."""
    out = []
    for s in spans:
        if "\n" not in text[s.start:s.end]:
            out.append(s)
            continue
        pos = s.start
        for piece in text[s.start:s.end].split("\n"):
            if piece.strip():
                out.append(Span(pos, pos + len(piece), s.type, piece, s.source))
            pos += len(piece) + 1
    return out


def _clean(spans: list[Span], text: str) -> list[Span]:
    out = []
    for s in _split_lines(spans, text):
        # trim whitespace / trailing punctuation
        st, en = s.start, s.end
        while st < en and text[st] in " \t\n\"'(“":
            if text[st] == "(" and ")" in text[st:en]:
                break          # keep "(415) 555-0187" whole — don't orphan the "("
            st += 1
        while en > st and text[en - 1] in " \t\n\"'),.;:”&":
            en -= 1
        if text[st:en].endswith(("'s", "’s")) and en - st > 3:
            en -= 2            # "Thibodeaux's" → hide "Thibodeaux", keep "'s" readable
        if en - st < 2:
            continue
        frag = text[st:en]
        if s.type in ("PERSON", "COMPANY", "OTHER") and ", " in frag:
            # "Founder, Cascadia" → "Cascadia": drop leading comma pieces of common words
            # when a later piece holds a rare (name-like) word. Addresses are untouched.
            from .detect_llm import _zipf, COMMON_ZIPF
            pieces = frag.split(", ")
            def rare(p):
                return any(_zipf(w) < COMMON_ZIPF for w in re.findall(r"[^\W\d_]+", p))
            k = 0
            while k < len(pieces) - 1 and not rare(pieces[k]) and any(rare(p) for p in pieces[k + 1:]):
                st += len(pieces[k]) + 2
                k += 1
            frag = text[st:en]
        if frag.lower() in _STOP or not re.search(r"[A-Za-z0-9]", frag):
            continue
        out.append(Span(st, en, s.type, frag, s.source))
    return out


def _drop_loose_ner(spans: list[Span], text: str) -> list[Span]:
    """spaCy sometimes wraps a real entity in surrounding words ("Confidential Acquisition of
    Cascadia Freight Systems &"). If a spaCy-only span contains a span from a stronger detector
    and everything outside it is common English, drop the loose spaCy span so the union in
    merge() doesn't swallow the clean entity (and give it a different placeholder)."""
    from .detect_llm import _zipf, COMMON_ZIPF
    strong = [s for s in spans if s.source not in ("ner", "variant")]
    out = []
    for s in spans:
        if s.source == "ner":
            inner = [x for x in strong if s.start <= x.start and x.end <= s.end and x.length < s.length]
            if inner:
                covered = sorted((x.start, x.end) for x in inner)
                rest, pos = [], s.start
                for a, b in covered:
                    rest.append(text[pos:a])
                    pos = max(pos, b)
                rest.append(text[pos:s.end])
                extra = " ".join(rest)
                words = re.findall(r"[^\W\d_]+", extra)
                # only when the extra part has non-name glue (a lowercase word or "&"): a full
                # name like "Jonathan Thibodeaux" around "Thibodeaux" must survive
                glue = any(w.islower() for w in words) or "&" in extra
                if glue and all(_zipf(w) >= COMMON_ZIPF for w in words):
                    continue
        out.append(s)
    return out


def merge(spans: list[Span], text: str) -> list[Span]:
    spans = sorted(_drop_loose_ner(_clean(spans, text), text), key=lambda s: (s.start, -s.end))
    groups: list[list[Span]] = []
    for s in spans:
        if groups and s.start < max(x.end for x in groups[-1]):
            groups[-1].append(s)
        else:
            groups.append([s])

    merged = []
    for g in groups:
        st, en = min(x.start for x in g), max(x.end for x in g)
        structured = [x for x in g if x.type in STRUCTURED and x.source == "rules"]
        if structured:
            best = max(structured, key=lambda x: x.length)
        else:
            best = min(g, key=lambda x: (-x.length, _PRIORITY.get(x.source, 9)))
        sources = sorted({x.source for x in g}, key=lambda x: _PRIORITY.get(x, 9))
        merged.append(Span(st, en, best.type, text[st:en], "+".join(sources)))
    return merged
