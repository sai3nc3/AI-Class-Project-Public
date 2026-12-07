"""Claude API cost estimation.

Two numbers per document:
  * ESTIMATE (before approval) — computed 100% locally. We deliberately do NOT call
    Anthropic's count_tokens endpoint here: that would transmit the payload to the
    cloud before the user clicks Approve, breaking the Airlock's gatekeeping rule.
  * ACTUAL (after send) — from the `usage` block Claude returns with each response.

Calibration (2026-12-06, claude-sonnet-5-5, 4 synthetic docs, exact counts from
count_tokens on fake data): sanitized payloads tokenize at ~2.2–2.4 chars/token
(placeholders like [PERSON_1] split into several tokens). `100 + chars/2.5`
over-estimates by 6–12% on every calibration doc — conservative on purpose.
"""
from __future__ import annotations

from dataclasses import dataclass

# USD per 1M tokens (input, output). Anthropic first-party rates, cached 2026-10-06.
PRICES: dict[str, tuple[float, float]] = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

CHARS_PER_TOKEN = 2.5
FIXED_OVERHEAD_TOKENS = 100
# Output length scales with the document: on the synthetic suite Claude Sonnet wrote
# 1.0–1.75× as many tokens as it read (the 1,172-token stress doc hit the old 2,048 cap).
# A fixed "700 tokens" guess under-estimated that doc by 2.4×, so we use a ratio.
DEFAULT_OUTPUT_RATIO = 1.5
MIN_RATIO, MAX_RATIO = 0.5, 3.0


def price(model: str) -> tuple[float, float]:
    return PRICES.get(model, PRICES["claude-sonnet-5-5"])


def estimate_input_tokens(*texts: str) -> int:
    chars = sum(len(t) for t in texts)
    return int(FIXED_OVERHEAD_TOKENS + chars / CHARS_PER_TOKEN)


def dollars(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = price(model)
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


@dataclass
class Estimate:
    model: str
    input_tokens: int
    output_typical: int
    output_max: int
    cost_typical: float
    cost_max: float


def estimate(model: str, system: str, task: str, payload: str,
             max_output: int, output_ratio: float | None = None) -> Estimate:
    tin = estimate_input_tokens(system, task, payload)
    ratio = output_ratio or DEFAULT_OUTPUT_RATIO
    typ = min(int(tin * ratio), max_output)
    return Estimate(model, tin, typ, max_output,
                    dollars(model, tin, typ), dollars(model, tin, max_output))


def output_ratio_from_log(records: list[dict]) -> float | None:
    """Mean output/input token ratio of recent real (non-mock) sends, from the audit log."""
    ratios = []
    for r in records:
        u = r.get("usage")
        if (r.get("event") == "sent" and r.get("provider") != "mock" and isinstance(u, dict)
                and u.get("input_tokens") and u.get("output_tokens")):
            ratios.append(u["output_tokens"] / u["input_tokens"])
    if not ratios:
        return None
    return max(MIN_RATIO, min(MAX_RATIO, sum(ratios) / len(ratios)))


def fmt(usd: float) -> str:
    return f"${usd:.4f}" if usd < 0.01 else f"${usd:.3f}"
