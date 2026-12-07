"""The Airlock — local web UI (Streamlit). Run:  streamlit run app.py

Phase 5 (human-in-the-loop review) + Phase 8 (mandatory onboarding, audit view).
Binds to localhost only (see .streamlit/config.toml).
"""
from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from airlock import audit, cloud, cost, detect_llm, gate
from airlock.ingest import load_bytes
from airlock.pipeline import analyze, build_payload
from airlock.placeholders import normalize, rehydrate
from airlock.preflight import check as preflight_check
from airlock.spans import ENTITY_TYPES, Span

ROOT = Path(__file__).resolve().parent
ONBOARD_FLAG = ROOT / ".airlock_onboarded"
SAMPLES = ROOT / "eval" / "docs"

COLORS = {
    "PERSON": "#f6c344", "COMPANY": "#7cc4fa", "EMAIL": "#b49cf5", "PHONE": "#8ee08e",
    "ADDRESS": "#f59c9c", "SSN": "#ff6b6b", "CREDIT_CARD": "#ff6b6b", "ACCOUNT": "#f7a76c",
    "OTHER": "#c9c9c9",
}

st.set_page_config(page_title="The Airlock", page_icon="🔒", layout="wide")
ss = st.session_state
for k, v in {"doc": None, "analysis": None, "excluded": set(), "extra": [], "result": None,
             "error": None, "onboarded": ONBOARD_FLAG.exists(), "ob_step": 0,
             "spent": 0.0, "sends": 0, "last_estimate": None, "cfg": None,
             "unredacted": {}}.items():
    ss.setdefault(k, v)


# --------------------------------------------------------------------------- onboarding
ONBOARDING = [
    ("1 · What The Airlock does",
     """Your document is scanned **on this computer**. Names, companies, emails, phone numbers,
addresses, account numbers, SSNs and card numbers are replaced with placeholders like `[PERSON_1]`.
Only the placeholder version is sent to Claude. When the answer comes back, the real values are
put back **locally**. The lookup table never leaves memory and is gone when you close the app.

**Nothing is sent until you click _Approve & Send_.**""",
     "I understand nothing leaves my machine until I approve it."),
    ("2 · Spotting what the detector missed",
     """Detection is good, not perfect. In the review screen, read the **right-hand (outgoing)**
column and look for:
- People referred to only by **nickname, initials or role** ("the Boise CEO", "JT")
- **Internal project codenames**, product names, deal names
- Numbers that identify something: **invoice, case, policy, employee IDs**
- **Combinations** that identify someone even without a name — job title + city + date
  (e.g. "our only female engineer in Tulsa, hired March 2021")

If you see one: type it into **Redact more text** and click *Add*.

If something was hidden that doesn't need to be, **double-click it** to unredact just that one
occurrence (you'll be asked to confirm). Before sending, you must tick a box affirming you reviewed
the redactions.""",
     "I will read the outgoing text myself before approving."),
    ("3 · Never send these — even redacted",
     """Some content should not go to a cloud model at all, even with names hidden:
- **Passwords, API keys, private keys, access codes**
- **Medical / health records**, diagnoses, prescriptions
- **Legally privileged** material (attorney–client) or anything under NDA that forbids it
- **Trade secrets** where the *content itself* is the secret (formulas, source code, pricing models)
- Data about **children**

Redaction hides *who*; it doesn't hide *what*. If the "what" is the secret, don't send it.""",
     "I will not send these categories."),
    ("4 · Checking the answer",
     """After Claude replies, real values are restored locally. Before you use the result:
- Check that **names are attached to the right facts** (did `[PERSON_1]`'s role stay with them?)
- Heed any **⚠ warnings**: Claude invented or mangled a placeholder — those are left marked, not guessed
- Make sure the answer still **means what you intended** — redaction can strip context Claude needed
- Every send is recorded in the **audit log** (sanitized text only)""",
     "I will review the restored answer before using it."),
]


def onboarding():
    st.title("🔒 Welcome to The Airlock")
    st.caption("A short required walkthrough before first use.")
    i = ss.ob_step
    title, body, ack = ONBOARDING[i]
    st.progress((i + 1) / len(ONBOARDING), text=f"Step {i + 1} of {len(ONBOARDING)}")
    st.subheader(title)
    st.markdown(body)
    ok = st.checkbox(ack, key=f"ack_{i}")
    c1, c2, _ = st.columns([1, 1, 4])
    if i > 0 and c1.button("← Back"):
        ss.ob_step -= 1
        st.rerun()
    label = "Finish" if i == len(ONBOARDING) - 1 else "Next →"
    if c2.button(label, disabled=not ok, type="primary"):
        if i == len(ONBOARDING) - 1:
            ONBOARD_FLAG.write_text("completed\n")
            ss.onboarded = True
        else:
            ss.ob_step += 1
        st.rerun()


# --------------------------------------------------------------------------- landing page
COST_DISCLAIMER = (
    "**Cost disclaimer.** The API cost analysis in this app was calibrated with **Anthropic Claude "
    "Sonnet** (`claude-sonnet-5-5`) cost estimates: \\$2 per 1M input tokens and \\$10 per 1M output "
    "tokens, with token counts measured on synthetic test documents. Other Claude models use their "
    "list prices with the same calibration. For OpenAI, Gemini or any other provider, estimates are "
    "computed at Claude Sonnet rates and are **not calibrated** for that provider. Always confirm with "
    "the provider's own pricing page. Prices as of 2026-10-06."
)

REFERENCE_LINKS = {
    "Claude (Anthropic)": [
        ("Get an API key", "https://platform.claude.com/keys/api-keys"),
        ("API documentation", "https://platform.claude.com/docs/en/home"),
        ("Model list", "https://platform.claude.com/docs/en/models/overview"),
        ("Pricing", "https://claude.com/pricing"),
    ],
    "OpenAI": [
        ("Get an API key", "https://platform.openai.com/api-keys"),
        ("API documentation", "https://developers.openai.com/api/docs"),
        ("Model list", "https://developers.openai.com/api/docs/models"),
        ("Pricing", "https://openai.com/business/pricing/#api"),
    ],
    "Google Gemini": [
        ("Get an API key", "https://aistudio.google.com/app/apikey"),
        ("API documentation", "https://ai.google.dev/gemini-api/docs"),
        ("Model list", "https://ai.google.dev/gemini-api/docs/models"),
        ("Pricing", "https://ai.google.dev/gemini-api/docs/pricing"),
    ],
}

PROVIDER_CHOICES = {
    "Claude (Anthropic) — recommended": "claude",
    "OpenAI": "openai",
    "Google Gemini": "gemini",
    "Offline demo mode (no cloud, no key)": "mock",
}
CLAUDE_MODELS = {
    "claude-sonnet-5-5 — recommended · cost-calibrated": "claude-sonnet-5-5",
    "claude-opus-5-5 — most capable Opus, 2× Sonnet price": "claude-opus-5-5",
    "claude-haiku-5-5 — cheapest, simple tasks": "claude-haiku-5-5",
}


def landing():
    st.title("🔒 The Airlock — Setup")
    st.caption("Choose which AI receives your **sanitized** text. Names, numbers and other sensitive "
               "values are replaced on this computer first; real values never leave it.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Question bank")
        n = 1
        choice = st.radio(f"**{n}. Which AI provider should receive the sanitized text?**",
                          list(PROVIDER_CHOICES), key="lp_provider")
        kind = PROVIDER_CHOICES[choice]
        n += 1

        provider, key, model = kind, None, None
        if kind == "claude":
            ant_ok = cloud.ant_ready()
            auth = st.radio(
                f"**{n}. How should the app sign in to Claude?**",
                ["Use my `ant` CLI login" + (" — detected ✓" if ant_ok else " — not signed in"),
                 "Paste a Claude API key"],
                index=0 if ant_ok else 1, key="lp_auth")
            n += 1
            if auth.startswith("Use my"):
                provider = "ant"
                if not ant_ok:
                    st.warning("No `ant` login found. Run `ant auth login` in a terminal, or paste a key.")
            else:
                provider = "anthropic"
        if provider in ("anthropic", "openai", "gemini"):
            key = st.text_input(
                f"**{n}. Paste your {'Claude' if provider == 'anthropic' else choice} API key**",
                type="password", key=f"lp_key_{provider}",
                help="Held in memory for this browser session only: never saved to disk, never "
                     "written to the audit log, and cleared when you close or refresh the page.")
            n += 1
        if kind == "claude":
            model = CLAUDE_MODELS[st.selectbox(f"**{n}. Which Claude model?**", list(CLAUDE_MODELS),
                                               key="lp_claude_model")]
            n += 1
        elif kind in ("openai", "gemini"):
            ref = REFERENCE_LINKS["OpenAI" if kind == "openai" else "Google Gemini"][2][1]
            model = st.text_input(
                f"**{n}. Which model?** ([see the model list]({ref}))",
                placeholder="type the exact model ID from the provider's model list",
                key=f"lp_model_{kind}").strip()
            n += 1
            st.caption("OpenAI and Gemini support is built from their public REST docs and hasn't "
                       "been tested against a live key yet. Use **Test connection** first.")
        else:
            model = "mock"

        st.info(COST_DISCLAIMER)
        ack = st.checkbox(f"**{n}. I understand that cost estimates are calibrated to Claude Sonnet "
                          "pricing and may not match other providers.**", key="lp_ack")

        missing = []
        if provider in ("anthropic", "openai", "gemini") and not key:
            missing.append("an API key")
        if not model:
            missing.append("a model")
        if provider == "ant" and not cloud.ant_ready():
            missing.append("an `ant` login")
        if not ack:
            missing.append("the disclaimer acknowledgement")
        cfg = cloud.ProviderConfig(provider, model or "", key)

        b1, b2, _ = st.columns([1, 1, 2])
        if b1.button("🔌 Test connection", disabled=bool(missing) or provider == "mock",
                     help="Sends a one-word 'ping' (no document content) to check the key and model."):
            with st.spinner("Contacting provider…"):
                ok, msg = cloud.test_connection(cfg)
            (st.success if ok else st.error)(msg)
        if b2.button("Continue →", type="primary", disabled=bool(missing)):
            ss.cfg = cfg
            st.rerun()
        if missing:
            st.caption("Still needed: " + ", ".join(missing) + ".")

    with right:
        st.subheader("Reference links")
        for prov, links in REFERENCE_LINKS.items():
            with st.container(border=True):
                st.markdown(f"**{prov}**")
                st.markdown(" · ".join(f"[{label}]({url})" for label, url in links))
        st.caption("Links open the provider's official pages. The Airlock never sends your key "
                   "anywhere except that provider's own API.")


# --------------------------------------------------------------------------- rendering
def highlight(text: str, marks: list[tuple[int, int, str, str]]) -> str:
    """marks: (start, end, type, tooltip) → HTML with colored spans."""
    out, pos = [], 0
    for s, e, typ, tip in sorted(marks):
        if s < pos:
            continue
        out.append(html.escape(text[pos:s]))
        out.append(
            f'<mark title="{html.escape(tip)}" style="background:{COLORS.get(typ, "#ccc")};'
            f'color:#111;border-radius:3px;padding:0 2px">{html.escape(text[s:e])}</mark>'
        )
        pos = e
    out.append(html.escape(text[pos:]))
    return ('<div style="white-space:pre-wrap;font-family:ui-monospace,Consolas,monospace;'
            'font-size:13px;line-height:1.55;max-height:520px;overflow:auto;padding:12px;'
            'border:1px solid rgba(128,128,128,.35);border-radius:6px">' + "".join(out) + "</div>")


def legend():
    st.markdown(" ".join(
        f'<span style="background:{c};color:#111;border-radius:3px;padding:1px 6px;margin-right:4px;'
        f'font-size:12px">{t}</span>' for t, c in COLORS.items()), unsafe_allow_html=True)


def reset_review():
    ss.excluded, ss.extra, ss.result, ss.error = set(), [], None, None
    ss.unredacted = {}


# --------------------------------------------------------------------------- review panels
AFFIRMATION = ("I affirm that I have reviewed the redactions (or lack of redactions) made to this "
               "document and consent to it being sent to the cloud")

_REVIEW_CSS = """
.ar-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
@media (max-width: 720px) { .ar-grid { grid-template-columns: 1fr; } }
.ar-title { font-weight: 600; margin: 0 0 6px; }
.ar-panel { white-space: pre-wrap; font-family: ui-monospace, Consolas, monospace; font-size: 13px;
            line-height: 1.55; max-height: 520px; overflow: auto; padding: 12px;
            border: 1px solid rgba(128,128,128,.35); border-radius: 6px; }
.ar-panel mark { color: #111; border-radius: 3px; padding: 0 2px; cursor: pointer; user-select: none; }
.ar-panel mark:hover { outline: 2px solid #e5484d; outline-offset: 1px; }
"""

_REVIEW_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  let root = parentElement.querySelector('.ar-root');
  if (!root) {
    root = document.createElement('div');
    root.className = 'ar-root';
    parentElement.appendChild(root);
  }
  root.innerHTML = data;            // built server-side with every document string HTML-escaped
  root.querySelectorAll('mark[data-s]').forEach((m) => {
    m.ondblclick = (e) => {
      e.preventDefault();
      const sel = window.getSelection && window.getSelection();
      if (sel) sel.removeAllRanges();
      setTriggerValue('unredact', m.dataset.s + ':' + m.dataset.e);
    };
  });
}
"""

review_panels = st.components.v2.component("airlock_review_panels", css=_REVIEW_CSS, js=_REVIEW_JS)


def _marked(text: str, marks: list[tuple[int, int, str, str, int, int]]) -> str:
    """marks: (start, end, type, tooltip, orig_start, orig_end) → escaped HTML with <mark>s that
    carry the ORIGINAL document offsets, so a double-click in either panel names one occurrence."""
    out, pos = [], 0
    for s, e, typ, tip, os_, oe in sorted(marks):
        if s < pos:
            continue
        out.append(html.escape(text[pos:s]))
        out.append(f'<mark data-s="{int(os_)}" data-e="{int(oe)}" title="{html.escape(tip)}" '
                   f'style="background:{COLORS.get(typ, "#ccc")}">{html.escape(text[s:e])}</mark>')
        pos = e
    out.append(html.escape(text[pos:]))
    return "".join(out)


def review_html(doc, final, sanitized, mapping) -> str:
    left = []
    for s in final:
        loc = doc.locate(s.start)
        where = f"p{loc.page} ¶{loc.paragraph + 1}" if loc else ""
        left.append((s.start, s.end, s.type,
                     f"{s.type} · {s.source} · {where} — double-click to unredact this occurrence",
                     s.start, s.end))
    right = [(a, b, s.type, f"{ph} — double-click to unredact this occurrence", s.start, s.end)
             for s, ph, a, b in mapping]
    return ('<div class="ar-grid">'
            '<div><p class="ar-title">Original (stays on this computer)</p>'
            f'<div class="ar-panel">{_marked(doc.text, left)}</div></div>'
            '<div><p class="ar-title">Outgoing to cloud (sanitized)</p>'
            f'<div class="ar-panel">{_marked(sanitized, right)}</div></div>'
            '</div>')


def md_escape(s: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>$~])", r"\\\1", s)


@st.dialog("Unredact this item?")
def confirm_unredact(key: tuple[int, int], text: str, typ: str, ph: str, where: str):
    st.markdown(f"Are you sure you want to unredact **“{md_escape(text)}”**?")
    st.caption(f"Only this one occurrence ({where}) will be sent to the cloud in plain text. Every "
               f"other occurrence stays hidden as `{ph}`. You can re-redact it before sending.")
    c1, c2 = st.columns(2)
    if c1.button("Yes, unredact", type="primary", width="stretch"):
        ss.unredacted[key] = {"text": text, "type": typ, "ph": ph, "where": where}
        ss.result = None
        st.rerun()
    if c2.button("Cancel", width="stretch"):
        st.rerun()


# --------------------------------------------------------------------------- sidebar
def sidebar():
    with st.sidebar:
        st.header("🔒 The Airlock")
        ok, msg = detect_llm.ollama_available()
        st.markdown(f"**Local LLM:** {'🟢 ' + msg if ok else '🟠 ' + msg}")
        cfg = ss.cfg
        icon = "🟠" if cfg.provider == "mock" else "🟢"
        st.markdown(f"**Cloud:** {icon} {cfg.label}" + ("" if cfg.provider == "mock" else f" · `{cfg.model}`"))
        if st.button("⚙ Change AI provider / key"):
            ss.cfg = None
            st.rerun()
        st.toggle("Use local LLM pass (Layer 2)", value=True, key="use_llm")
        st.divider()
        st.markdown("**API spend**")
        all_time = sum((r.get("usage") or {}).get("cost_usd", 0) for r in audit.read_log(100000)
                       if r.get("event") == "sent")
        st.metric("This session", cost.fmt(ss.spent), f"{ss.sends} send(s)", delta_color="off")
        st.metric("All time", cost.fmt(all_time), help="Summed from the local audit log (actual usage).")
        pin, pout = cost.price(cfg.model)
        if cfg.provider == "mock":
            st.caption("Offline demo mode: sends cost \\$0.")
        else:
            basis = cfg.model if cfg.cost_calibrated else "Claude Sonnet rates (not calibrated for this provider)"
            st.caption(f"Priced at {basis}: \\${pin:.2f} in / \\${pout:.2f} out per 1M tokens")
        st.divider()
        with st.expander("Audit log (sanitized only)"):
            for rec in audit.read_log(20):
                st.caption(f"{rec['timestamp'][:19]} · {rec['event'].upper()} · {rec['provider']}")
                st.code(rec["sanitized_payload"][:400] + ("…" if len(rec["sanitized_payload"]) > 400 else ""),
                        language=None)
        if st.button("Replay onboarding"):
            ONBOARD_FLAG.unlink(missing_ok=True)
            ss.onboarded, ss.ob_step = False, 0
            st.rerun()


# --------------------------------------------------------------------------- main
def main():
    sidebar()
    st.title("The Airlock")
    st.caption("Sensitive data is replaced locally before anything reaches the cloud.")

    # ---- 1. ingest
    c1, c2 = st.columns([2, 1])
    up = c1.file_uploader("Upload a document (.txt or .pdf)", type=["txt", "pdf"])
    samples = sorted(p.name for p in SAMPLES.glob("*") if p.suffix in (".txt", ".pdf")) if SAMPLES.exists() else []
    sample = c2.selectbox("…or load a synthetic sample", ["—"] + samples)
    src = None
    if up is not None:
        src = (up.getvalue(), up.name)
    elif sample != "—":
        src = ((SAMPLES / sample).read_bytes(), sample)

    if src and (ss.doc is None or ss.doc.name != src[1]):
        try:
            ss.doc = load_bytes(*src)
            ss.analysis = None
            reset_review()
        except Exception as exc:
            st.error(f"Could not read file: {exc}")
            return
    if ss.doc is None:
        st.info("Upload a document to begin.")
        return

    doc = ss.doc
    if ss.analysis is None:
        with st.spinner("Scanning locally (Layer 1 rules + Layer 2 contextual pass)…"):
            ss.analysis = analyze(doc, use_llm=ss.get("use_llm", True))
    an = ss.analysis
    st.caption(f"**{doc.name}** · {len(doc.text):,} chars · "
               f"{max((p.page for p in doc.paragraphs), default=1)} page(s) · "
               f"Layer 2 detectors: {', '.join(an.layer2_active)}")
    for n in an.notes:
        st.warning(n)
    if an.unflagged:
        st.caption(f"ⓘ The local LLM verifier released {len(an.unflagged)} generic phrase(s) that "
                   "spaCy had flagged as names (headings, titles, labels): "
                   + ", ".join(f"“{p}”" for p in an.unflagged)
                   + ". If any of them *is* sensitive, add it under **Redact more text**.")

    # ---- 2. build outgoing payload from current review state
    sanitized, vault, mapping, final = build_payload(doc.text, an.spans, ss.excluded, ss.extra,
                                                     set(ss.unredacted))

    # ---- 3. side-by-side review (double-click a redaction to unredact that one occurrence)
    st.subheader("Airlock review")
    legend()
    st.info("💡 **Tip:** double-click any highlighted redaction (in either panel) to unredact "
            "**just that one occurrence**. You'll be asked to confirm, and you can re-redact it "
            "before sending. To restore a word *everywhere*, untick it in **Detected items** below.")
    result = review_panels(data=review_html(doc, final, sanitized, mapping),
                           key=f"review_{doc.name}", on_unredact_change=lambda: None)
    if result is not None and getattr(result, "unredact", None):
        try:
            s0, e0 = (int(x) for x in str(result.unredact).split(":"))
            hit = next((s for s in final if s.start == s0 and s.end == e0), None)
        except ValueError:
            hit = None
        if hit is not None:
            loc = doc.locate(hit.start)
            where = f"page {loc.page}, paragraph {loc.paragraph + 1}" if loc else "this spot"
            confirm_unredact((hit.start, hit.end), hit.text, hit.type,
                             vault.placeholder_for(hit.type, hit.text), where)

    if ss.unredacted:
        with st.container(border=True):
            st.markdown(f"**Unredacted by you ({len(ss.unredacted)}): these occurrences will be sent "
                        "in plain text**")
            for key_, item in sorted(ss.unredacted.items()):
                c1, c2 = st.columns([5, 1])
                c1.markdown(f"“{md_escape(item['text'])}” · {item['type']} · {item['where']} "
                            f"(other occurrences stay hidden as `{item['ph']}`)")
                if c2.button("Re-redact", key=f"rr_{key_[0]}_{key_[1]}"):
                    del ss.unredacted[key_]
                    ss.result = None
                    st.rerun()

    # ---- 4. controls: un-mark false positives / redact more
    st.markdown("#### Detected items")
    st.caption("Untick **Redact** to restore a harmless word (false positive). Applies to every occurrence.")
    rows: dict[str, dict] = {}
    for s in sorted(an.spans + ss.extra, key=lambda x: x.start):
        k = s.text.casefold()
        if k not in rows:
            loc = doc.locate(s.start)
            rows[k] = {"Redact": k not in ss.excluded, "Text": s.text, "Type": s.type,
                       "Placeholder": vault.by_key.get((s.type, normalize(s.type, s.text)), "—"),
                       "Found by": s.source, "First seen": f"p{loc.page} ¶{loc.paragraph + 1}" if loc else "", "_k": k}
    if rows:
        df = pd.DataFrame(rows.values())
        edited = st.data_editor(
            df.drop(columns=["_k"]), hide_index=True, width="stretch",
            disabled=["Text", "Type", "Placeholder", "Found by", "First seen"], key=f"ed_{doc.name}_{len(ss.extra)}",
        )
        new_excl = {df["_k"][i] for i, r in edited.iterrows() if not r["Redact"]}
        if new_excl != ss.excluded:
            ss.excluded = new_excl
            ss.result = None
            st.rerun()

    with st.form("manual", clear_on_submit=True):
        st.markdown("**Redact more text** (anything the detector missed)")
        f1, f2, f3 = st.columns([3, 1, 1])
        manual = f1.text_input("Exact text to hide", label_visibility="collapsed", placeholder="e.g. Project Bluebird")
        mtype = f2.selectbox("Type", ENTITY_TYPES, label_visibility="collapsed")
        if f3.form_submit_button("Add") and manual.strip():
            hits = detect_llm.find_all(doc.text, manual.strip())
            if not hits:
                st.warning("Text not found in document.")
            else:
                ss.extra += [Span(a, b, mtype, doc.text[a:b], "user") for a, b in hits]
                ss.excluded.discard(manual.strip().casefold())
                ss.result = None
                st.rerun()

    # ---- 5. task + gate
    st.subheader("Send to Claude")
    task = st.text_area("Task instruction", "Summarize this document and list the action items, with owners.",
                        height=80)
    # Words the user deliberately released: un-ticked (everywhere) or double-click unredacted
    # (one occurrence). Pre-flight must not block on those, but still checks everything else.
    allow = set(ss.excluded) | {item["text"].casefold() for item in ss.unredacted.values()}
    pf = preflight_check(sanitized, task, vault, allow)
    if pf.ok:
        st.success("Pre-flight leak check: ✅ no structured identifiers or original values in outgoing payload.")
    else:
        st.error("Pre-flight leak check: ⛔ sending is **blocked**.\n\n" + "\n".join(f"- {f}" for f in pf.findings))

    # Cost estimate — computed locally; nothing is sent to estimate it.
    typical = cost.output_ratio_from_log(audit.read_log(50))
    cfg = ss.cfg
    est = cloud.estimate_cost(sanitized, task, typical, model=cfg.model)
    with st.container(border=True):
        st.markdown(f"**Estimated API cost for this document** · {cfg.label} · `{cfg.model}`")
        e1, e2, e3 = st.columns(3)
        e1.metric("Likely cost", cost.fmt(est.cost_typical))
        e2.metric("Worst case", cost.fmt(est.cost_max),
                  help=f"If Claude writes the maximum {est.output_max:,} output tokens.")
        e3.metric("Input tokens (est.)", f"~{est.input_tokens:,}")
        basis = (f"~{est.output_typical:,} tokens, {typical:.1f}× the input (your recent average)" if typical
                 else f"~{est.output_typical:,} tokens, 1.5× the input (default until you have sent a few)")
        st.caption(f"Output estimate: {basis}. Estimated locally — the document is not sent anywhere "
                   f"to price it. Leans high on purpose.")
        if cfg.provider == "mock":
            st.caption("Offline demo mode — this send costs \\$0.")
        elif not cfg.cost_calibrated:
            st.warning("This estimate uses **Claude Sonnet** rates. It is not calibrated for "
                       f"{cfg.label} — check that provider's pricing page.")
        st.caption("ⓘ Cost analysis calibrated with Anthropic Claude Sonnet cost estimates.")

    # ---- required review affirmation (bottom of the page, bound to this exact payload)
    st.markdown("#### Final review")
    st.caption("Scroll through the whole review above before affirming. Sending stays locked until "
               "you tick the box. Any change to the redactions or the task un-ticks it.")
    payload_digest = gate.digest(sanitized, task)
    affirmed = st.checkbox(AFFIRMATION, key=f"affirm_{payload_digest[:16]}")

    b1, b2, _ = st.columns([1, 1, 4])
    approve = b1.button("✅ Approve & Send", type="primary", disabled=not (pf.ok and affirmed),
                        help=None if affirmed else "Tick the affirmation above to enable sending.")
    if b2.button("✖ Cancel"):
        ss.doc, ss.analysis = None, None
        reset_review()
        st.rerun()
    if pf.ok and not affirmed:
        st.caption("🔒 Approve & Send unlocks after you affirm your review.")

    if approve and affirmed:
        token = gate.approve(sanitized, task)     # the ONLY place tokens are minted
        review = {
            "affirmation": AFFIRMATION,
            "affirmed_at": datetime.now(timezone.utc).isoformat(),
            "payload_sha256": payload_digest,
            "instances_unredacted": len(ss.unredacted),
            "unredacted_types": sorted({i["type"] for i in ss.unredacted.values()}),
            "terms_unflagged_everywhere": len(ss.excluded),
        }
        try:
            with st.spinner(f"Sending sanitized text to {cfg.label}…"):
                resp = cloud.send(sanitized, task, token, vault, allowlist=allow, cfg=cfg,
                                  review=review)
            sent = {ph for _, ph, _, _ in mapping}
            ss.result = (resp, rehydrate(resp.text, vault, sent))
            ss.last_estimate = est
            ss.spent += resp.cost_usd
            ss.sends += 1
            ss.error = None
        except cloud.PreflightBlocked as exc:
            ss.error = str(exc)
        except gate.GateError as exc:
            ss.error = f"Gate: {exc}"
        except Exception as exc:
            ss.error = f"Cloud request failed: {exc}"

    if ss.error:
        st.error(ss.error)

    # ---- 6. results
    if ss.result:
        resp, rh = ss.result
        st.subheader("Result (real values restored locally)")
        if rh.unknown:
            st.warning("⚠ Claude used placeholders that don't exist in this session (hallucinated): "
                       + ", ".join(rh.unknown) + ". They are left marked with ⚠ — check those sentences.")
        if rh.altered:
            st.warning("⚠ Claude altered placeholder formatting, so these could not be restored: "
                       + ", ".join(rh.altered))
        if not rh.unknown and not rh.altered:
            st.success(f"All placeholders restored cleanly ({sum(rh.restored.values())} replacements).")
        if resp.provider != "mock":
            pe = ss.last_estimate
            vs = f" (estimated {cost.fmt(pe.cost_typical)})" if pe else ""
            calibrated = resp.provider in ("ant", "anthropic") and resp.model in cost.PRICES
            label = "Actual cost" if calibrated else "Cost at Claude Sonnet rates"
            st.info(f"**{label}: {cost.fmt(resp.cost_usd)}**{vs} — "
                    f"{resp.input_tokens:,} input + {resp.output_tokens:,} output tokens on {resp.model}."
                    + ("" if calibrated else " Token counts are actual; check the provider's own "
                       "pricing for the real charge."))
        if resp.truncated:
            st.warning(f"⚠ The answer hit the {cloud.MAX_OUTPUT_TOKENS:,}-token output limit and was "
                       "**cut off**. Try a narrower task, or split the document.")
        st.markdown(rh.text.replace("$", r"\$"))   # "$18,500 … $2,340" must not render as LaTeX
        with st.expander("Raw cloud response (what Claude actually saw / wrote)"):
            st.caption(f"provider: {resp.provider} · model: {resp.model}")
            st.code(resp.text, language=None)


if ss.cfg is None:
    landing()
elif not ss.onboarded:
    onboarding()
else:
    main()
