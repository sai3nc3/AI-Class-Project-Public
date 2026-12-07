"""Phase 8 — privacy-safe audit log.

Logs timestamp, provider, model, the SANITIZED payload and the raw (still
placeholdered) cloud response. Never logs original values or the vault —
only per-type placeholder counts. Pre-flight findings are already masked.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path(os.environ.get("AIRLOCK_AUDIT_LOG", Path(__file__).resolve().parent.parent / "logs" / "audit.jsonl"))


def log_event(event, provider, model, task, sanitized_payload, sanitized_response, findings, vault,
              usage: dict | None = None, review: dict | None = None) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,                         # "sent" | "blocked"
        "provider": provider,
        "model": model,
        "task": task,                           # already pre-flight checked
        "sanitized_payload": sanitized_payload,
        "sanitized_response": sanitized_response,
        "placeholder_counts": vault.type_counts(),
        "preflight_findings": findings,
        "usage": usage,                         # tokens + USD cost (no content)
        "review": review,                       # user affirmation + count of manual unredactions
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_log(limit: int = 50) -> list[dict]:
    if not LOG_PATH.exists():
        return []
    lines = LOG_PATH.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(l) for l in reversed(lines) if l.strip()]
