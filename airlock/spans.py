"""Shared span type + entity-type vocabulary."""
from __future__ import annotations

from dataclasses import dataclass

# Entity types the MVP protects (plan Phase 1 scope).
ENTITY_TYPES = [
    "PERSON", "COMPANY", "EMAIL", "PHONE", "ADDRESS",
    "SSN", "CREDIT_CARD", "ACCOUNT", "OTHER",
]

# Structured (deterministic) types — preferred when spans tie.
STRUCTURED = {"EMAIL", "PHONE", "SSN", "CREDIT_CARD", "ACCOUNT"}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    type: str
    text: str
    source: str  # "rules" | "llm" | "ner" | "heuristic" | "user" | "variant"

    def overlaps(self, other: "Span") -> bool:
        return self.start < other.end and other.start < self.end

    @property
    def length(self) -> int:
        return self.end - self.start
