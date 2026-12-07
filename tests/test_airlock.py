import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from airlock import cloud, detect_rules, gate, preflight  # noqa: E402
from airlock.ingest import load_path, load_txt  # noqa: E402
from airlock.pipeline import analyze, build_payload  # noqa: E402
from airlock.placeholders import Vault, rehydrate  # noqa: E402


# ---------------- Layer 1
def test_luhn():
    assert detect_rules.luhn_ok("4111111111111111")
    assert not detect_rules.luhn_ok("4111111111111112")


def test_rules_types():
    t = "Email a.b@x.com, call (415) 555-0187, SSN 512-48-3906, card 4111 1111 1111 1111."
    types = {s.type for s in detect_rules.detect(t)}
    assert {"EMAIL", "PHONE", "SSN", "CREDIT_CARD"} <= types


def test_invalid_card_still_flagged_as_account():
    spans = detect_rules.detect("ref 4111 1111 1111 1112 end")
    assert any(s.type == "ACCOUNT" for s in spans)   # over-flag, never drop


def test_account_manager_not_flagged():
    assert not detect_rules.detect("Please ask the Account Manager.")


# ---------------- Ingestion / position tracking
def test_txt_locate():
    doc = load_txt(b"Para one.\n\nPara two has Bob.")
    loc = doc.locate(doc.text.index("Bob"))
    assert (loc.page, loc.paragraph) == (1, 1)


def test_pdf_pages():
    doc = load_path(ROOT / "eval" / "docs" / "04_contract.pdf")
    loc = doc.locate(doc.text.index("Raj Patel"))
    assert loc.page == 2


# ---------------- Placeholders
def test_consistent_placeholders_and_variants():
    doc = load_txt(b"Dana Whitfield met Bob Jones. Later, Dana Whitfield emailed. Whitfield agreed.")
    an = analyze(doc, use_llm=False)
    sanitized, vault, _, _ = build_payload(doc.text, an.spans, set(), [])
    assert "Whitfield" not in sanitized and "Dana" not in sanitized
    ph = vault.by_key[("PERSON", "dana whitfield")]
    assert sanitized.count(ph) == 3


def test_rehydrate_and_hallucination():
    v = Vault()
    p1 = v.placeholder_for("PERSON", "Alice Smith")
    r = rehydrate(f"{p1} met [PERSON_7] and [Person_1].", v, {p1})
    assert "Alice Smith" in r.text
    assert r.unknown == ["[PERSON_7]"]
    assert "[Person_1]" in r.altered


# ---------------- Gate + pre-flight
def test_gate_requires_matching_token():
    v = Vault()
    with pytest.raises(gate.GateError):
        cloud.send("hello", "summarize", None, v)
    tok = gate.approve("hello", "summarize")
    with pytest.raises(gate.GateError):
        cloud.send("hello EDITED", "summarize", tok, v)


def test_gate_token_single_use(monkeypatch, tmp_path):
    monkeypatch.setenv("AIRLOCK_PROVIDER", "mock")
    monkeypatch.setattr("airlock.audit.LOG_PATH", tmp_path / "a.jsonl")
    v = Vault()
    tok = gate.approve("hello", "summarize")
    cloud.send("hello", "summarize", tok, v)
    with pytest.raises(gate.GateError):
        cloud.send("hello", "summarize", tok, v)


def test_preflight_blocks_and_allowlist(monkeypatch, tmp_path):
    monkeypatch.setattr("airlock.audit.LOG_PATH", tmp_path / "a.jsonl")
    v = Vault()
    v.placeholder_for("PERSON", "Alice Smith")
    assert not preflight.check("Contact x@y.com", "summarize", v).ok
    assert not preflight.check("Alice Smith said hi", "summarize", v).ok
    assert not preflight.check("fine", "email bob@corp.com the result", v).ok   # task is checked too
    assert preflight.check("[PERSON_1] said hi", "summarize", v).ok
    assert preflight.check("Call 555-123-4567", "s", v, allowlist={"555-123-4567"}).ok
    tok = gate.approve("Contact x@y.com", "s")
    with pytest.raises(cloud.PreflightBlocked):
        cloud.send("Contact x@y.com", "s", tok, v)


def test_audit_never_contains_originals(monkeypatch, tmp_path):
    monkeypatch.setenv("AIRLOCK_PROVIDER", "mock")
    log = tmp_path / "a.jsonl"
    monkeypatch.setattr("airlock.audit.LOG_PATH", log)
    doc = load_path(ROOT / "eval" / "docs" / "02_hr_memo.txt")
    an = analyze(doc, use_llm=False)
    sanitized, vault, _, _ = build_payload(doc.text, an.spans, set(), [])
    cloud.send(sanitized, "summarize", gate.approve(sanitized, "summarize"), vault)
    body = log.read_text(encoding="utf-8")
    for secret in ["512-48-3906", "Rebecca Lindqvist", "tomas.herrera88@gmail.com"]:
        assert secret not in body


def test_eval_docs_zero_structured_leaks():
    for name in ["01_client_email.txt", "02_hr_memo.txt", "03_vendor_dispute.txt", "04_contract.pdf"]:
        doc = load_path(ROOT / "eval" / "docs" / name)
        an = analyze(doc, use_llm=False)
        sanitized, vault, _, _ = build_payload(doc.text, an.spans, set(), [])
        assert preflight.check(sanitized, "summarize", vault).ok, name


# ---------------- Cost estimation
def test_cost_math():
    from airlock import cost
    assert cost.price("claude-sonnet-5-5") == (2.00, 10.00)
    assert abs(cost.dollars("claude-sonnet-5-5", 1_000_000, 0) - 2.00) < 1e-9
    assert abs(cost.dollars("claude-sonnet-5-5", 0, 1_000_000) - 10.00) < 1e-9


def test_estimate_is_conservative_vs_calibration():
    # exact counts from count_tokens on the 4 synthetic docs (2026-12-06)
    from airlock import cost
    for chars, actual in [(1101, 508), (1292, 550), (1414, 596), (1495, 655)]:
        est = cost.estimate_input_tokens("x" * chars)
        assert actual <= est <= actual * 1.25


def test_estimate_makes_no_network_calls(monkeypatch):
    import requests, subprocess
    def boom(*a, **k):
        raise AssertionError("cost estimate must stay local")
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(requests, "post", boom)
    monkeypatch.setattr(requests, "get", boom)
    est = cloud.estimate_cost("[PERSON_1] met [COMPANY_1].", "summarize")
    assert est.cost_typical < est.cost_max


def test_same_name_different_detector_types_share_placeholder():
    v = Vault()
    p = v.placeholder_for("COMPANY", "Copperleaf Software Inc.")
    v.add_alias("COMPANY", "Copperleaf", p)
    assert v.placeholder_for("PERSON", "Copperleaf") == p      # spaCy mislabel → same entity
    assert v.placeholder_for("PERSON", "Jordan Pike") != p


def test_spans_never_cross_line_breaks():
    doc = load_txt(b"Summary\nCopperleaf Software Inc. billed us. We then emailed Copperleaf about it.\n\nBackground\nMore text.")
    an = analyze(doc, use_llm=False)
    sanitized, vault, _, final = build_payload(doc.text, an.spans, set(), [])
    assert all("\n" not in s.text for s in final)
    assert sanitized.startswith("Summary\n") and "Background\n" in sanitized
    ph = [p for p, o in vault.originals.items() if "Copperleaf" in o][0]
    assert sanitized.count(ph) == 2          # full name + bare "Copperleaf" share one placeholder


def test_api_key_never_logged_or_printed(monkeypatch, tmp_path):
    log = tmp_path / "a.jsonl"
    monkeypatch.setattr("airlock.audit.LOG_PATH", log)
    cfg = cloud.ProviderConfig("mock", "mock", api_key="sk-SECRET-123")
    assert "SECRET" not in repr(cfg)
    v = Vault()
    cloud.send("hello", "summarize", gate.approve("hello", "summarize"), v, cfg=cfg)
    assert "SECRET" not in log.read_text(encoding="utf-8")


def test_non_claude_cost_uses_sonnet_rates():
    est = cloud.estimate_cost("x" * 1000, "t", model="some-other-vendor-model")
    ref = cloud.estimate_cost("x" * 1000, "t", model="claude-sonnet-5-5")
    assert est.cost_typical == ref.cost_typical
    assert not cloud.ProviderConfig("openai", "some-model", "k").cost_calibrated
    assert cloud.ProviderConfig("ant", "claude-sonnet-5-5").cost_calibrated


# ---------------- Stress-test regressions (eval/docs/05_stress_test.txt)
def test_obfuscated_email_channel_and_initials_detected():
    t = "Mail ignacio.dm at halvorsenbaptiste dot com or jane [at] acme [dot] co [dot] uk; see #nj-core. J.T. agreed. We met in the U.S. at 5 P.M."
    found = {(s.type, s.text) for s in detect_rules.detect(t)}
    assert ("EMAIL", "ignacio.dm at halvorsenbaptiste dot com") in found
    assert ("EMAIL", "jane [at] acme [dot] co [dot] uk") in found
    assert ("OTHER", "#nj-core") in found
    assert ("PERSON", "J.T.") in found
    assert not any(s.text in ("U.S.", "P.M.") for s in detect_rules.detect(t))


def test_accented_names_possessives_initials_share_placeholder():
    doc = load_txt("Zoë Ångström-Okafor wrote this. Zoë signed. Jonathan Thibodeaux (J.T.) is out; "
                   "dinner at Mr. Thibodeaux's house.".encode("utf-8"))
    an = analyze(doc, use_llm=False)
    sanitized, vault, _, _ = build_payload(doc.text, an.spans, set(), [])
    zoe = vault.placeholder_for("PERSON", "Zoë Ångström-Okafor")
    jt = vault.placeholder_for("PERSON", "Jonathan Thibodeaux")
    assert sanitized.count(zoe) == 2, sanitized
    assert sanitized.count(jt) == 3, sanitized
    assert f"{jt}'s house" in sanitized


def test_month_name_person_does_not_eat_dates():
    from airlock.detect_llm import find_all
    from airlock.spans import Span
    doc = load_txt(b"Our buyer, a woman named April May, called. April agreed. We expand in May and close May 5.")
    an = analyze(doc, use_llm=False)
    # spaCy alone reads "April May" as a date; the local LLM (or the user) flags it as a name.
    named = [Span(a, b, "PERSON", doc.text[a:b], "user") for a, b in find_all(doc.text, "April May")]
    sanitized, vault, _, _ = build_payload(doc.text, an.spans, set(), named)
    assert "April agreed" not in sanitized            # bare first name hidden
    assert "in May and close May 5" in sanitized       # dates left alone
    assert preflight.check(sanitized, "summarize", vault).ok


def test_output_estimate_scales_with_document():
    from airlock import cost
    small = cloud.estimate_cost("x" * 500, "t")
    big = cloud.estimate_cost("x" * 3000, "t")
    assert big.output_typical > small.output_typical
    assert cost.output_ratio_from_log([{"event": "sent", "provider": "ant",
                                        "usage": {"input_tokens": 100, "output_tokens": 150}}]) == 1.5


# ---------------- User PDF regressions (eval/docs/06_user_northstar_brief.pdf)
def test_pdf_wraps_and_ligatures_are_cleaned():
    from airlock.ingest import clean_text
    t = clean_text("SSN 900-12-\n3456, mail elena.vance@northstar-\nlogistics.example, Chief Operating Oﬃcer")
    assert "900-12-3456" in t and "elena.vance@northstar-logistics.example" in t and "Officer" in t
    found = {s.text for s in detect_rules.detect(t)}
    assert "900-12-3456" in found          # 9xx area ⇒ typed ACCOUNT, still hidden
    assert "elena.vance@northstar-logistics.example" in found


def test_rare_word_backstop_and_generic_clause_filter():
    from airlock import detect_llm as d
    names = {s.text for s in d.detect_rare_proper("Ask Priyanka Venkataraman-Shah (CFO) about the Key Personnel list.")}
    assert "Priyanka Venkataraman-Shah" in names and not any("Key" in n for n in names)
    assert d._generic_clause("Revenue grew 14% to $38.2M")
    assert not d._generic_clause("Our only female welding supervisor at the Tulsa plant, hired March 2021")
    assert not d._generic_clause("Pacific Commercial Bank")


def test_common_company_word_does_not_spread():
    doc = load_txt(b"Wire funds via Pacific Commercial Bank today. Sales in the Pacific Northwest grew.")
    an = analyze(doc, use_llm=False)
    sanitized, vault, _, _ = build_payload(doc.text, an.spans, set(), [])
    bank = vault.placeholder_for("COMPANY", "Pacific Commercial Bank")
    assert sanitized.count(bank) == 1      # the region is not mistaken for the bank


def test_table_wrapped_name_shares_placeholder():
    doc = load_txt(b"We are buying Cascadia Freight Systems this quarter.\nFounder, Cascadia\nFreight Systems\nmore text")
    an = analyze(doc, use_llm=False)
    sanitized, vault, _, _ = build_payload(doc.text, an.spans, set(), [])
    ph = vault.placeholder_for("COMPANY", "Cascadia Freight Systems")
    assert sanitized.count(ph) == 2 and "Freight Systems" not in sanitized, sanitized


# ---------------- Per-occurrence unredaction (double-click)
def test_unredact_single_instance_only():
    doc = load_txt(b"Dana Whitfield called. Later Dana Whitfield emailed dana@acme.com.")
    an = analyze(doc, use_llm=False)
    _, vault, _, final = build_payload(doc.text, an.spans, set(), [])
    first = next(s for s in final if s.text == "Dana Whitfield")
    sanitized, vault2, _, _ = build_payload(doc.text, an.spans, set(), [], {(first.start, first.end)})
    ph = vault2.placeholder_for("PERSON", "Dana Whitfield")
    assert sanitized.startswith("Dana Whitfield called.")     # this occurrence released
    assert sanitized.count(ph) == 1                           # the other stays hidden
    assert "dana@acme.com" not in sanitized
    # pre-flight: blocked without the allowance, passes with it
    assert not preflight.check(sanitized, "s", vault2).ok
    assert preflight.check(sanitized, "s", vault2, {"dana whitfield"}).ok


def test_audit_records_review_affirmation(monkeypatch, tmp_path):
    import json
    monkeypatch.setenv("AIRLOCK_PROVIDER", "mock")
    log = tmp_path / "a.jsonl"
    monkeypatch.setattr("airlock.audit.LOG_PATH", log)
    cloud.send("hello", "s", gate.approve("hello", "s"), Vault(),
               review={"affirmation": "I affirm…", "instances_unredacted": 1})
    rec = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["review"]["affirmation"] == "I affirm…" and rec["review"]["instances_unredacted"] == 1


def test_preflight_still_blocks_fragment_outside_released_phrase():
    v = Vault()
    p = v.placeholder_for("PERSON", "Dana Whitfield")
    v.add_alias("PERSON", "Whitfield", p)
    # "Dana Whitfield" released once, but a bare "Whitfield" elsewhere is still a leak
    assert not preflight.check("Dana Whitfield called. Whitfield agreed.", "s", v, {"dana whitfield"}).ok


def test_verifier_never_releases_fragment_of_flagged_name(monkeypatch):
    from airlock import detect_llm as d
    from airlock.spans import Span
    t = "Wen Zhao (Procurement) agreed. Wen noted the Residential Address field."
    spans = [Span(0, 8, "PERSON", "Wen Zhao", "ner"), Span(31, 34, "PERSON", "Wen", "ner"),
             Span(44, 63, "COMPANY", "Residential Address", "ner")]
    # a verifier that (wrongly) labels everything GENERIC
    monkeypatch.setattr(d, "_ollama_json", lambda prompt, num_predict=0: " ".join(
        f'{{"phrase": "{p}", "label": "GENERIC"}}' for p in ["Wen", "Residential Address"]))
    kept, dropped = d.verify_candidates(t, spans)
    assert "Wen" not in dropped and any(s.text == "Wen" for s in kept)
    assert "Residential Address" in dropped
