"""Phase 6 — cloud handoff.

`send()` and `test_connection()` are the ONLY functions in the codebase that talk to a
cloud API. `send()`:
  1. verifies the user's ApprovalToken against the exact payload (gate),
  2. runs the pre-flight backstop (hard block on any finding),
  3. sends only the sanitized text + task,
  4. writes a sanitized-only audit record (never the API key).

Providers (chosen on the landing page via a ProviderConfig):
  ant        Claude via the `ant` CLI OAuth login (no key)       ← calibrated default
  anthropic  Claude via the Anthropic Python SDK + API key
  openai     OpenAI Chat Completions REST + API key              (cost not calibrated)
  gemini     Google Gemini generateContent REST + API key        (cost not calibrated)
  mock       offline stand-in, no network
Without a config (CLI / eval / tests): ANTHROPIC_API_KEY → anthropic, else ant login → ant,
else mock. Force with AIRLOCK_PROVIDER=anthropic|ant|mock.
"""
from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import requests

from . import audit, cost, gate, preflight
from .placeholders import Vault

CLOUD_MODEL = os.environ.get("AIRLOCK_CLOUD_MODEL", "claude-sonnet-5-5")
MAX_OUTPUT_TOKENS = 4096   # 2048 truncated a 1.2k-token stress doc mid-answer
HTTP_TIMEOUT = 180

SYSTEM = (
    "You are assisting with a business document that has been privacy-redacted. "
    "Sensitive values were replaced by placeholders like [PERSON_1], [COMPANY_2], [EMAIL_1]. "
    "Treat each placeholder as an opaque proper noun. Reproduce placeholders EXACTLY "
    "(same brackets, capitals and number) whenever you refer to them. Never invent new "
    "placeholders, never guess the real values, and do not comment on the redaction."
)

PROVIDER_LABELS = {
    "ant": "Claude (ant CLI login)",
    "anthropic": "Claude (API key)",
    "openai": "OpenAI",
    "gemini": "Google Gemini",
    "mock": "Offline demo (no cloud)",
}


class PreflightBlocked(RuntimeError):
    def __init__(self, result: preflight.PreflightResult):
        super().__init__("Pre-flight leak check failed: " + "; ".join(result.findings))
        self.result = result


@dataclass
class ProviderConfig:
    provider: str                                   # key of PROVIDER_LABELS
    model: str
    api_key: str | None = field(default=None, repr=False)   # memory only; never logged

    @property
    def label(self) -> str:
        return PROVIDER_LABELS.get(self.provider, self.provider)

    @property
    def is_claude(self) -> bool:
        return self.provider in ("ant", "anthropic")

    @property
    def cost_calibrated(self) -> bool:
        return self.model in cost.PRICES and self.is_claude


@dataclass
class CloudResponse:
    text: str
    provider: str
    model: str
    input_tokens: int = 0       # actual, from the API's usage block (estimated for mock)
    output_tokens: int = 0
    cost_usd: float = 0.0       # 0 for mock; Claude-Sonnet-rate equivalent for non-Claude
    truncated: bool = False     # hit MAX_OUTPUT_TOKENS — the answer was cut off


def _user_content(payload: str, task: str) -> str:
    return f"TASK: {task}\n\nDOCUMENT:\n<document>\n{payload}\n</document>"


# ----------------------------------------------------------------- provider detection

def ant_path() -> str | None:
    cand = os.environ.get("AIRLOCK_ANT_PATH") or shutil.which("ant")
    if not cand:
        default = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "ant" / "ant.exe"
        cand = str(default) if default.exists() else None
    return cand


@functools.lru_cache(maxsize=1)
def _ant_logged_in() -> bool:
    exe = ant_path()
    if not exe:
        return False
    try:
        out = subprocess.run([exe, "auth", "status"], capture_output=True, timeout=15)
        return b"Logged in" in out.stdout + out.stderr
    except Exception:
        return False


def ant_ready() -> bool:
    return _ant_logged_in()


def provider_name() -> str:
    forced = os.environ.get("AIRLOCK_PROVIDER")
    if forced in ("anthropic", "ant", "mock"):
        return forced
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if _ant_logged_in():
        return "ant"
    return "mock"


def default_config() -> ProviderConfig:
    p = provider_name()
    return ProviderConfig(p, "mock" if p == "mock" else CLOUD_MODEL, os.environ.get("ANTHROPIC_API_KEY"))


def estimate_cost(payload: str, task: str, output_ratio: float | None = None,
                  model: str | None = None) -> cost.Estimate:
    """Local-only pre-approval estimate — never touches the network. Unknown (non-Claude)
    models are priced at Claude Sonnet rates; see the disclaimer in the UI."""
    return cost.estimate(model or CLOUD_MODEL, SYSTEM, _user_content(payload, task), "",
                         MAX_OUTPUT_TOKENS, output_ratio)


# ----------------------------------------------------------------- provider calls
# Each returns (text, input_tokens, output_tokens).

def _call_ant(content: str, cfg: ProviderConfig, max_tokens: int) -> tuple[str, int, int]:
    """Body goes over stdin (UTF-8) — avoids Windows' ~32k command-line limit and
    keeps document text out of the process list."""
    body = {"model": cfg.model, "max_tokens": max_tokens, "system": SYSTEM,
            "messages": [{"role": "user", "content": content}]}
    out = subprocess.run(
        [ant_path(), "messages", "create", "--format", "json", "--format-error", "json"],
        input=json.dumps(body).encode("utf-8"), capture_output=True, timeout=HTTP_TIMEOUT,
    )
    if out.returncode != 0:
        raise RuntimeError(f"ant CLI error: {out.stderr.decode('utf-8', 'replace')[:500]}")
    msg = json.loads(out.stdout.decode("utf-8"))
    text = "".join(b.get("text", "") for b in msg.get("content", []) if b.get("type") == "text")
    u = msg.get("usage") or {}
    return text, int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))


def _call_anthropic(content: str, cfg: ProviderConfig, max_tokens: int) -> tuple[str, int, int]:
    import anthropic

    client = anthropic.Anthropic(api_key=cfg.api_key) if cfg.api_key else anthropic.Anthropic()
    msg = client.messages.create(model=cfg.model, max_tokens=max_tokens, system=SYSTEM,
                                 messages=[{"role": "user", "content": content}])
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    return text, msg.usage.input_tokens, msg.usage.output_tokens


def _call_openai(content: str, cfg: ProviderConfig, max_tokens: int) -> tuple[str, int, int]:
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"},
        json={"model": cfg.model, "max_completion_tokens": max_tokens,
              "messages": [{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": content}]},
        timeout=HTTP_TIMEOUT,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"OpenAI error {r.status_code}: {r.text[:400]}")
    data = r.json()
    text = data["choices"][0]["message"].get("content") or ""
    u = data.get("usage") or {}
    return text, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))


def _call_gemini(content: str, cfg: ProviderConfig, max_tokens: int) -> tuple[str, int, int]:
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{cfg.model}:generateContent",
        headers={"x-goog-api-key": cfg.api_key or "", "Content-Type": "application/json"},
        json={"systemInstruction": {"parts": [{"text": SYSTEM}]},
              "contents": [{"role": "user", "parts": [{"text": content}]}],
              "generationConfig": {"maxOutputTokens": max_tokens}},
        timeout=HTTP_TIMEOUT,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"Gemini error {r.status_code}: {r.text[:400]}")
    data = r.json()
    parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts)
    u = data.get("usageMetadata") or {}
    return text, int(u.get("promptTokenCount", 0)), int(u.get("candidatesTokenCount", 0))


def _call_mock(content: str, cfg: ProviderConfig, max_tokens: int) -> tuple[str, int, int]:
    """Deterministic offline stand-in: echoes first sentences (placeholders intact)."""
    doc = content.split("<document>\n", 1)[-1].rsplit("\n</document>", 1)[0]
    task = content.split("\n", 1)[0].removeprefix("TASK: ")
    sentences = re.split(r"(?<=[.!?])\s+", doc.strip())
    text = f"[MOCK RESPONSE — offline demo mode]\nTask: {task}\n\nSummary: {' '.join(sentences[:4])}"
    return text, cost.estimate_input_tokens(SYSTEM, content), len(text) // 4


_CALLS = {"ant": _call_ant, "anthropic": _call_anthropic, "openai": _call_openai,
          "gemini": _call_gemini, "mock": _call_mock}


def test_connection(cfg: ProviderConfig) -> tuple[bool, str]:
    """Explicit user-clicked check on the landing page. Sends a fixed 'ping' — never document
    content — so it doesn't need the document approval gate."""
    if cfg.provider == "mock":
        return True, "Offline demo mode — no connection needed."
    try:
        text, _, _ = _CALLS[cfg.provider]("Reply with exactly: OK", cfg, 16)
        return True, f"Connected to {cfg.label} · {cfg.model} (replied: {text.strip()[:20]!r})"
    except Exception as exc:
        return False, str(exc)[:300]


def send(payload: str, task: str, token: gate.ApprovalToken | None, vault: Vault,
         allowlist: set[str] | None = None, cfg: ProviderConfig | None = None,
         review: dict | None = None) -> CloudResponse:
    cfg = cfg or default_config()
    gate.verify(token, payload, task)                                   # Phase 5
    pf = preflight.check(payload, task, vault, allowlist)               # Phase 6 backstop
    if not pf.ok:
        audit.log_event("blocked", cfg.provider, cfg.model, task, payload, None, pf.findings, vault)
        raise PreflightBlocked(pf)
    text, tin, tout = _CALLS.get(cfg.provider, _call_mock)(_user_content(payload, task), cfg,
                                                          MAX_OUTPUT_TOKENS)
    usd = 0.0 if cfg.provider == "mock" else cost.dollars(cfg.model, tin, tout)
    audit.log_event("sent", cfg.provider, cfg.model, task, payload, text, [], vault,
                    usage={"input_tokens": tin, "output_tokens": tout, "cost_usd": round(usd, 6),
                           "cost_basis": cfg.model if cfg.cost_calibrated else "claude-sonnet-5-5 rates",
                           "truncated": tout >= MAX_OUTPUT_TOKENS},
                    review=review)
    return CloudResponse(text, cfg.provider, cfg.model, tin, tout, usd,
                         truncated=tout >= MAX_OUTPUT_TOKENS)
