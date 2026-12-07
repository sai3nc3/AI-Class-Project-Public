"""Glue: document → detections → sanitized payload. Pure, UI-independent."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import detect_llm, detect_rules
from .ingest import Document
from .merge import merge
from .placeholders import Vault, expand_variants, normalize, sanitize
from .spans import Span


@dataclass
class Analysis:
    doc: Document
    spans: list[Span]                  # final flagged spans (after user edits)
    layer2_active: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    unflagged: list[str] = field(default_factory=list)   # generic phrases the verifier released


def analyze(doc: Document, use_llm: bool = True) -> Analysis:
    l1 = detect_rules.detect(doc.text)
    l2 = detect_llm.detect(doc.text, use_llm=use_llm)
    merged = merge(l1 + l2.spans, doc.text)
    unflagged: list[str] = []
    if l2.llm_ok:                       # verifier needs the local LLM; without it, keep everything
        merged, unflagged = detect_llm.verify_candidates(doc.text, merged)
        if unflagged:
            l2.active.append("LLM verifier")
    return Analysis(doc, merged, l2.active, l2.notes + doc.warnings, unflagged)


def propagate(spans: list[Span], text: str) -> list[Span]:
    """If a value is flagged once, flag every other occurrence of it too
    (a detector may only have caught some mentions)."""
    covered = [(s.start, s.end) for s in spans]
    extra = []
    seen = set()
    for s in spans:
        key = s.text.casefold()
        if key in seen:
            continue
        seen.add(key)
        for a, b in detect_llm.find_all(text, s.text):
            if not any(x <= a < y or x < b <= y for x, y in covered):
                extra.append(Span(a, b, s.type, text[a:b], s.source))
                covered.append((a, b))
    return extra


def _wrapped_fragments(spans: list[Span], text: str) -> dict[int, tuple[Span, str]]:
    """Pairs of same-type spans separated only by a line break whose joined text is a name found
    elsewhere in the document. Returns {id(span): (span, full_name_text)} for both pieces."""
    known = {normalize(s.type, s.text): s.text for s in spans}
    out: dict[int, tuple[Span, str]] = {}
    ordered = sorted(spans, key=lambda x: x.start)
    for a, b in zip(ordered, ordered[1:]):
        gap = text[a.end:b.start]
        if a.type != b.type or "\n" not in gap or gap.strip():
            continue
        full = known.get(normalize(a.type, f"{a.text} {b.text}"))
        if full:
            out[id(a)] = (a, full)
            out[id(b)] = (b, full)
    return out


def build_payload(text: str, spans: list[Span], excluded: set[str], extra_redactions: list[Span],
                  instance_excluded: set[tuple[int, int]] | None = None,
                  ) -> tuple[str, Vault, list, list[Span]]:
    """Apply user edits, expand variants, and produce the sanitized payload.

    excluded:          casefolded span texts the user un-marked (false positives) — ALL occurrences
    extra_redactions:  spans the user manually added
    instance_excluded: (start, end) of single occurrences the user unredacted by double-click —
                       only that occurrence is sent in plain text; every other one stays hidden
    """
    active = [s for s in spans if s.text.casefold() not in excluded]
    active = merge(active + extra_redactions, text)
    active = merge(active + propagate(active, text), text)
    vault = Vault()
    wrapped = _wrapped_fragments(active, text)
    # Pass 1: multi-word entities first (document order), so their name fragments
    # can be registered as aliases before any single-word span claims its own number.
    # "Multi-word" is judged after normalizing, so "Mr. Thibodeaux's" counts as one word
    # and reuses Jonathan Thibodeaux's placeholder instead of claiming a new one.
    multi = [s for s in active
             if len(normalize(s.type, s.text).split()) > 1 and id(s) not in wrapped]
    for s in sorted(multi, key=lambda x: x.start):
        vault.placeholder_for(s.type, s.text)
    # Table cells that wrap a name onto two lines ("Cascadia" / "Freight Systems") share the
    # full name's placeholder; sanitize() then prints it once.
    for s, full in wrapped.values():
        vault.add_alias(s.type, s.text, vault.placeholder_for(s.type, full))
    variants = [v for v in expand_variants(active, text, vault) if v.text.casefold() not in excluded]
    # Pass 2: everything else (single words reuse an alias when one exists).
    for s in sorted(active, key=lambda x: x.start):
        vault.placeholder_for(s.type, s.text)
    final = sorted(active + variants, key=lambda x: x.start)
    if instance_excluded:
        # Placeholders are still assigned above, so numbering of the *other* occurrences is
        # unchanged when the user unredacts one instance.
        final = [s for s in final
                 if not any(s.start < b and a < s.end for a, b in instance_excluded)]
    sanitized, mapping = sanitize(text, final, vault)
    return sanitized, vault, mapping, final
