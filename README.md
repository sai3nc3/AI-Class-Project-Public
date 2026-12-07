# The Airlock: a local privacy proxy for cloud AI

**Project page:** https://sai3nc3.github.io/AI-Class-Project-Public/

The Airlock sits between your sensitive business documents and a cloud LLM. It finds names,
companies, emails, phone numbers, addresses, account numbers, SSNs and card numbers **on your
machine**, swaps them for consistent placeholders (`[PERSON_1]`, `[COMPANY_2]` …), lets you review
exactly what will leave, sends only the sanitized text, and restores the real values locally when
the answer comes back.

**Sensitive data never leaves your machine, and nothing is sent without your explicit approval.**

> This is a class project (Claude 101). It's an MVP: useful for learning and demos. It is not a
> certified compliance tool. Always read what's going out before you approve it.

## Why it has to run locally

The whole point is that your documents stay on your computer. So The Airlock is a small local web
app (Streamlit on `127.0.0.1`) with a local LLM (Ollama). It is **not** a hosted website: a hosted
version would mean uploading the sensitive document to someone else's server, which is exactly what
it exists to prevent. The project page above is a description only.

## Quick start (Windows)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m spacy download en_core_web_sm

# Recommended: local LLM for context-aware detection (≈2 GB; uses the GPU if available)
winget install Ollama.Ollama
ollama pull qwen2.5:3b

# Cloud (pick one on the app's setup page):
#  • Claude via the Anthropic CLI, no API key needed:
#      https://github.com/anthropics/anthropic-cli/releases  →  ant auth login
#  • or paste a Claude / OpenAI / Gemini API key on the setup page (kept in memory only)
#  • or choose "Offline demo mode" (no cloud at all)

.\.venv\Scripts\streamlit.exe run app.py
```

Open http://localhost:8501. On macOS/Linux, use `python3 -m venv .venv` and `.venv/bin/…`.

## Using it

1. **Setup page.** Choose which AI receives the sanitized text, how to sign in, and the model.
   Links to each provider's key, docs, model and pricing pages are there too.
2. **Onboarding (first run).** A short required walkthrough: what to look for, what never to
   send, and how to check the answer.
3. **Load a `.txt` or `.pdf`.** Detection runs locally.
4. **Review side by side.** Original on the left, outgoing text on the right.
   - **Double-click** any highlight to unredact *just that one occurrence*, after an
     "Are you sure you want to unredact …?" confirmation. **Re-redact** undoes it.
   - Untick an item in *Detected items* to restore a harmless word everywhere.
   - *Redact more text* hides anything the detectors missed.
5. **Check the cost estimate**, computed locally, before anything is sent.
6. **Affirm and send.** At the bottom you must tick *"I affirm that I have reviewed the redactions
   (or lack of redactions) made to this document and consent to it being sent to the cloud."*
   Any later change un-ticks it.
7. **Read the answer** with real names restored locally. Invented or altered placeholders are
   flagged ⚠, never guessed.

## How it works

| Step | What happens | Code |
|---|---|---|
| Ingest | `.txt` / `.pdf` → text with page, paragraph and character offsets; ligatures normalized; table-wrapped items rejoined | `airlock/ingest.py` |
| Layer 1 | Regex + validation (Luhn, SSN rules): emails (including "x at y dot com"), phones, SSNs, cards, IBAN/accounts, addresses, initials, chat channels | `airlock/detect_rules.py` |
| Layer 2 | Local LLM (Ollama) + spaCy NER + heuristics + a rare-word name backstop; a second local-LLM pass releases generic headings | `airlock/detect_llm.py` |
| Merge | Union of overlapping spans, leaning toward over-flagging | `airlock/merge.py` |
| Placeholders | Same entity → same placeholder ("J.T.", "Jonathan Thibodeaux", "Mr. Thibodeaux's" → one) | `airlock/placeholders.py` |
| Review | Side-by-side panels, double-click per-occurrence unredaction, required affirmation | `app.py` |
| Gate | A cloud call needs an approval token bound to the SHA-256 of the exact payload | `airlock/gate.py` |
| Pre-flight | Layer 1 re-run on the final payload + task; any leftover original value ⇒ **hard block** | `airlock/preflight.py` |
| Cloud | Claude (via `ant` CLI or key), OpenAI, Gemini, or offline mock | `airlock/cloud.py` |
| Rehydrate | Placeholders → real values locally; hallucination check | `airlock/placeholders.py` |
| Cost | Local pre-send estimate; actual cost from the API's usage data afterwards | `airlock/cost.py` |
| Audit | JSONL log: timestamp, provider, **sanitized** text, usage, review affirmation | `airlock/audit.py` |

The real ⇄ placeholder lookup table exists **only in memory** for the session. It is never written
to disk, logged, or sent. API keys entered on the setup page are never saved or logged.

## Results (synthetic documents, all fake data)

| Test | Leak rate | Over-flag rate |
|---|---|---|
| Stress test doc, **unseen**, before fixes | **9.8%** (5 / 51) | 14.9% |
| Hand-made PDF, before fixes | **6.1%** (5 / 82) | 21.7% |
| All 6 documents after fixes | **0.0%** (0 / 223) | 3.1% (6 / 195) |

With Claude Sonnet, answers contained 100% of the expected facts, with no invented placeholders.
Each document cost about **1–2¢**.

**Read these numbers honestly.** The "before" rows are the real measure of unseen data. The
detectors were then fixed against those same documents, so the 0% shows the fixes work but is not
an independent accuracy score. More unseen test documents are the next step.

## Configuration

| Env var | Default |
|---|---|
| `AIRLOCK_PROVIDER` | auto (CLI/eval/tests): `anthropic` if `ANTHROPIC_API_KEY` set → `ant` if logged in → `mock` |
| `AIRLOCK_CLOUD_MODEL` | `claude-sonnet-5-5` |
| `AIRLOCK_LOCAL_MODEL` | `qwen2.5:3b` |
| `AIRLOCK_OLLAMA_URL` | `http://127.0.0.1:11434` |
| `AIRLOCK_ANT_PATH` | `ant` on PATH, else `%LOCALAPPDATA%\Programs\ant\ant.exe` |
| `AIRLOCK_AUDIT_LOG` | `logs/audit.jsonl` |

**Cost disclaimer:** cost estimates are calibrated with Anthropic Claude Sonnet pricing ($2 / $10
per 1M input/output tokens). Other providers are priced at Sonnet rates and are not calibrated.

## Evaluation and tests

```powershell
.\.venv\Scripts\python.exe eval\run_eval.py              # leak + over-flag rate, local only, free
.\.venv\Scripts\python.exe eval\run_eval.py --only 05    # one document
.\.venv\Scripts\python.exe eval\run_eval.py --cloud      # + answer quality via Claude (costs a few cents)
.\.venv\Scripts\python.exe -m pytest -q                  # unit tests
python tests\ui_browser_check.py <dir>                   # optional browser test (needs Playwright + running app)
```

## Known limitations

- **No OCR.** Scanned PDFs with no text layer are flagged with a warning and not scanned.
- **Descriptions that identify someone without a name** ("our only female welding supervisor in
  Tulsa, hired March 2021") are not reliably caught. That's what the human review is for.
- The local LLM (3B parameters) is not deterministic; the rule layer and rare-word backstop are
  there so recall doesn't depend on it alone.
- OpenAI and Gemini support is written against their public REST APIs but has **not been tested
  with live keys**. Use *Test connection* first.
- A name fragment ("Smith") is restored as the full original ("John Smith").

## License

No license file yet. All rights reserved by the author until one is added.
