"""Phase 3, Layer 2 — contextual detection.

Three detectors are unioned (over-flag by design):
  1. Local LLM via Ollama (http://localhost:11434) — catches context-dependent
     items: client names, codenames, "our merger with X", etc.
  2. spaCy NER (en_core_web_sm) — PERSON / ORG, fully local.
  3. Heuristics — titles ("Mr.", "Dr."), company suffixes ("Inc", "LLC"),
     codename patterns ("Project Falcon").
Each available detector runs; the UI reports which ones were active.

The LLM returns *strings*, not offsets, so every occurrence of each returned
string is located in the text (plan amendment #1).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import requests

from .spans import Span

OLLAMA_URL = os.environ.get("AIRLOCK_OLLAMA_URL", "http://127.0.0.1:11434")
LOCAL_MODEL = os.environ.get("AIRLOCK_LOCAL_MODEL", "qwen2.5:3b")
CHUNK_CHARS = 1200   # smaller chunks → shorter model output → no runaway lists

_TYPE_MAP = {
    "PERSON": "PERSON", "NAME": "PERSON", "PEOPLE": "PERSON",
    "COMPANY": "COMPANY", "ORG": "COMPANY", "ORGANIZATION": "COMPANY", "CLIENT": "COMPANY",
    "EMAIL": "EMAIL", "PHONE": "PHONE", "ADDRESS": "ADDRESS", "LOCATION": "ADDRESS",
    "SSN": "SSN", "CREDIT_CARD": "CREDIT_CARD", "ACCOUNT": "ACCOUNT",
    "ACCOUNT_NUMBER": "ACCOUNT", "PROJECT": "OTHER", "CODENAME": "OTHER",
}

PROMPT = """You are a privacy filter. Find every DISTINCT piece of sensitive information in the text below.
List each distinct item ONCE, even if it appears many times.
Sensitive means: names of people, names of companies/clients/vendors/partners, internal project
codenames, named sites/facilities/warehouses/deals, email addresses, phone numbers, street addresses,
account/ID numbers, SSNs, card numbers, and any party named in confidential business facts
(e.g. a merger target).
Do NOT include money amounts, dates, job titles or generic headings.
When unsure, INCLUDE it. Copy each item EXACTLY as it appears in the text.
Keep items SHORT: return each name on its own. For "the Ridgeway warehouse at 12 Oak St" return
"Ridgeway" (CODENAME) and "12 Oak St" (ADDRESS) as two separate items, never one long phrase.

Respond with JSON only, in this form:
{{"entities": [{{"text": "<exact text>", "type": "PERSON|COMPANY|EMAIL|PHONE|ADDRESS|ACCOUNT|SSN|CREDIT_CARD|CODENAME"}}]}}

TEXT:
\"\"\"
{chunk}
\"\"\""""


@dataclass
class Layer2Result:
    spans: list[Span] = field(default_factory=list)
    active: list[str] = field(default_factory=list)   # detectors that ran
    notes: list[str] = field(default_factory=list)
    llm_ok: bool = False                               # local LLM ran (enables the verifier)


# ---------------------------------------------------------------- helpers

def find_all(text: str, needle: str) -> list[tuple[int, int]]:
    """Every case-insensitive, word-bounded occurrence of `needle` in `text`."""
    needle = needle.strip()
    if len(needle) < 2:
        return []
    pat = re.escape(needle).replace(r"\ ", r"\s+")
    left = r"(?<!\w)" if needle[0].isalnum() else ""
    right = r"(?!\w)" if needle[-1].isalnum() else ""
    return [(m.start(), m.end()) for m in re.finditer(left + pat + right, text, re.IGNORECASE)]


def _chunks(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Line-based chunks of at most ~size chars. (Splitting only on blank lines produced one
    oversized chunk for PDFs, whose text has few blank lines, plus an empty separator chunk.)"""
    out, cur = [], ""
    for line in text.splitlines(keepends=True):
        if len(cur) + len(line) > size and cur.strip():
            out.append(cur)
            cur = ""
        cur += line
    if cur.strip():
        out.append(cur)
    return out


_ITEM_RX = re.compile(r'\{\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"type"\s*:\s*"([^"]*)"\s*\}')


def _parse_items(content: str) -> tuple[list[dict], bool]:
    """Parse the model's JSON. If it was cut off (small models sometimes repeat items until they
    hit the token cap), salvage every complete {"text","type"} object instead of dropping the
    whole chunk. Returns (items, was_salvaged)."""
    try:
        items = json.loads(content).get("entities", [])
        return [i for i in items if isinstance(i, dict)], False
    except (json.JSONDecodeError, AttributeError):
        items = []
        for m in _ITEM_RX.finditer(content):
            try:
                items.append({"text": json.loads(f'"{m.group(1)}"'), "type": m.group(2)})
            except json.JSONDecodeError:
                continue
        return items, True


# ---------------------------------------------------------------- LLM

def ollama_available(timeout: float = 1.5) -> tuple[bool, str]:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=timeout)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        if not any(m == LOCAL_MODEL or m.split(":")[0] == LOCAL_MODEL for m in models):
            return False, f"Ollama running but model '{LOCAL_MODEL}' not pulled (run: ollama pull {LOCAL_MODEL})"
        return True, f"Ollama · {LOCAL_MODEL}"
    except Exception:
        return False, "Ollama not reachable on " + OLLAMA_URL


def _ollama_json(prompt: str, num_predict: int = 1024) -> str:
    r = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": LOCAL_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0, "num_predict": num_predict, "num_ctx": 4096},
        },
        timeout=90,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]


_CALENDAR = {"january", "february", "march", "april", "may", "june", "july", "august", "september",
             "october", "november", "december", "monday", "tuesday", "wednesday", "thursday",
             "friday", "saturday", "sunday"}


def _generic_clause(val: str) -> bool:
    """The small model sometimes ignores 'no money amounts or dates' and returns whole ordinary
    sentences ("Revenue grew 14% to $38.2M", "The apple harvest pricing index"). Drop an LLM
    item if it is ≥3 words and, apart from its first word, contains no proper noun, acronym or
    rare word. Anything naming someone/somewhere ("…welding supervisor at the Tulsa plant…")
    still passes, so descriptive identifiers the LLM catches are kept."""
    has_number = bool(re.search(r"\d", val))
    # drop numbers/money/percent tokens first, so the "M" in "$38.2M" isn't read as a name
    words = re.findall(r"[^\W\d_][\w'\-]*", re.sub(r"[$€£]?\d[\d,.]*\s?[%MKBmkb]?\b", " ", val))
    if len(words) < 3 and not (has_number and len(words) >= 2):
        return False
    for i, w in enumerate(words):
        if w.lower() in _CALENDAR:
            continue
        if (i > 0 and w[0].isupper()) or (len(w) > 1 and w.isupper()) or _zipf(w) < COMMON_ZIPF:
            return False
    return True


def detect_llm(text: str, notes: list[str] | None = None) -> list[Span]:
    spans: list[Span] = []
    salvaged = 0
    for chunk in _chunks(text):
        items, was_salvaged = _parse_items(_ollama_json(PROMPT.format(chunk=chunk)))
        salvaged += was_salvaged
        seen = set()
        for it in items:
            val = str(it.get("text", "")).strip()
            if not val or val.casefold() in seen or _generic_clause(val):
                continue
            seen.add(val.casefold())
            typ = _TYPE_MAP.get(str(it.get("type", "OTHER")).upper().replace(" ", "_"), "OTHER")
            for s, e in find_all(text, val):
                spans.append(Span(s, e, typ, text[s:e], "llm"))
    if salvaged and notes is not None:
        notes.append(f"Local LLM output was cut off in {salvaged} chunk(s); complete items were "
                     "recovered. Review the outgoing text carefully.")
    return spans


# ---------------------------------------------------------------- verifier (cuts over-flagging)

# Per-phrase NAME/GENERIC labels with examples. (A first "keep/drop lists" version let the 3B
# model keep almost everything; this form labelled 19/19 test phrases correctly, incl. the
# traps "Hunter Bank" and "April May" as NAME.)
VERIFY_PROMPT = """Classify each phrase from a business document as NAME or GENERIC.
NAME = the proper name of one specific person, company, organization, bank, product, project or place.
GENERIC = a heading, section title, column label, job title, card/document type, or ordinary phrase that does not name anyone.
Examples: "Executive Summary" -> GENERIC; "Chief Financial Officer" -> GENERIC; "Billing Address" -> GENERIC;
"Corporate Credit Card" -> GENERIC; "John Smith" -> NAME; "Summit Capital Partners" -> NAME; "Lakeside Bank" -> NAME.
If a phrase could be a person's or company's name, answer NAME.

Respond with JSON only: {{"results": [{{"phrase": "...", "label": "NAME|GENERIC"}}]}}

PHRASES:
{items}"""
_VERDICT_RX = re.compile(r'"phrase"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"label"\s*:\s*"(NAME|GENERIC)"')
VERIFY_BATCH = 25

COMMON_ZIPF = 3.0   # wordfreq Zipf score; >= 3.0 ≈ appears ≥ 1 per million English words


def _zipf(word: str) -> float:
    try:
        from wordfreq import zipf_frequency
    except ImportError:          # no wordfreq → treat everything as rare → nothing is dropped
        return 0.0
    return zipf_frequency(word.lower(), "en")


def all_common_words(phrase: str) -> bool:
    words = re.findall(r"[^\W\d_]+", phrase)
    return bool(words) and all(_zipf(w) >= COMMON_ZIPF for w in words)


def verify_candidates(text: str, spans: list[Span]) -> tuple[list[Span], list[str]]:
    """Second local-LLM pass that un-flags generic headings/titles that spaCy or the heuristics
    mistook for names. Safety rules (over-flag bias preserved):
      • only spans found *solely* by spaCy/heuristics are eligible — never rules, LLM or user;
      • only phrases made entirely of common English words — any rare word ("Kowalski",
        "Nightjar") makes the phrase ineligible, so real names with unusual words can't be lost;
      • a phrase is dropped only if the model explicitly labels it GENERIC.
    Returns (kept_spans, dropped_phrases)."""
    # Words that are part of a longer flagged name in this document ("Wen" in "Wen Zhao") are
    # name fragments, not generic words. The verifier must never release them.
    name_parts = {w.casefold() for s in spans if s.type in ("PERSON", "COMPANY", "OTHER")
                  for w in re.findall(r"[^\W\d_][\w'’\-]*", s.text)
                  if len(re.findall(r"[^\W\d_]+", s.text)) >= 2}

    def is_eligible(s: Span) -> bool:
        if s.text.casefold() in name_parts:
            return False
        return (set(s.source.split("+")) <= {"ner", "heuristic", "rare", "variant"}
                and s.type in ("PERSON", "COMPANY", "OTHER") and all_common_words(s.text))

    eligible: dict[str, str] = {}
    for s in spans:
        if is_eligible(s):
            line_start = text.rfind("\n", 0, s.start) + 1
            line_end = text.find("\n", s.end)
            line = text[line_start:line_end if line_end != -1 else len(text)].strip()
            eligible.setdefault(s.text, line[:160])
    if not eligible:
        return spans, []
    drop: set[str] = set()
    phrases = list(eligible)
    for i in range(0, len(phrases), VERIFY_BATCH):
        batch = phrases[i:i + VERIFY_BATCH]
        try:
            raw = _ollama_json(VERIFY_PROMPT.format(items="\n".join(f'- "{p}"' for p in batch)),
                               num_predict=40 * len(batch) + 100)
        except Exception:
            continue                          # verifier failed → keep this batch flagged
        for m in _VERDICT_RX.finditer(raw):   # tolerant of cut-off JSON
            phrase = m.group(1).strip()
            if m.group(2) == "GENERIC" and phrase in eligible:
                drop.add(phrase)
    # only weak spans are removed; the same text found by rules/LLM elsewhere stays flagged
    kept = [s for s in spans if not (s.text in drop and is_eligible(s))]
    return kept, sorted(drop)


# ---------------------------------------------------------------- spaCy

_nlp = None


def _spacy():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    return _nlp


_NER_MAP = {"PERSON": "PERSON", "ORG": "COMPANY", "FAC": "ADDRESS"}


def detect_ner(text: str) -> list[Span]:
    spans = []
    for ent in _spacy()(text).ents:
        typ = _NER_MAP.get(ent.label_)
        if typ and len(ent.text.strip()) > 1:
            # strip possessive "'s" so "Acme's" maps to "Acme"
            s, e = ent.start_char, ent.end_char
            if text[s:e].endswith(("'s", "’s")):
                e -= 2
            spans.append(Span(s, e, typ, text[s:e], "ner"))
    return spans


# ---------------------------------------------------------------- heuristics

_CAP = r"[A-Z][a-zA-Z'\-]+"
TITLED_PERSON = re.compile(rf"\b(?:Mr|Mrs|Ms|Mx|Dr|Prof|Sir|Madam)\.?\s+(?:{_CAP}\s+)?{_CAP}")
COMPANY_SUFFIX = re.compile(
    rf"\b(?:{_CAP}|&|and|of)(?:[ \t]+(?:{_CAP}|&|and|of))*[ \t]+"   # same line only
    r"(?:Inc|LLC|L\.L\.C|Ltd|Corp|Corporation|Company|Co|Group|Holdings|Partners|LLP|PLC|GmbH|AG|S\.A|Technologies|Industries|Bank|Capital|Ventures|Labs|Systems|Solutions)\b\.?"
)
CODENAME = re.compile(rf"\b(?:Project|Operation|Codename|Code-name|Initiative)\s+{_CAP}(?:\s+{_CAP})?")
# "Marcus Oyelaran <m.oyelaran@x.com>" / "Name (name@x.com)"
NAME_BEFORE_EMAIL = re.compile(rf"({_CAP}(?:\s+{_CAP}){{1,3}})\s*[<(]\s*[\w.%+\-]+@")
SIGNATURE =re.compile(rf"(?im)^(?:regards|sincerely|best|thanks|cheers|from|to|attn|cc),?\s*\n?\s*({_CAP}(?:\s+{_CAP}){{1,2}})\s*$")


def detect_heuristic(text: str) -> list[Span]:
    spans = []
    for m in TITLED_PERSON.finditer(text):
        spans.append(Span(m.start(), m.end(), "PERSON", m.group(), "heuristic"))
    for m in COMPANY_SUFFIX.finditer(text):
        s = m.start()
        # don't swallow leading function words ("and Acme Corp")
        lead = re.match(r"(?:(?:and|of|&)\s+)+", m.group())
        if lead:
            s += lead.end()
        # "Confidential Acquisition of Cascadia Freight Systems" → start at the first rare word
        # ("Cascadia"), when there is one. All-common names ("Pacific Commercial Bank") stay whole.
        words = list(re.finditer(r"[^\W\d_][\w'\-]*|&", text[s:m.end()]))
        rare = [w for w in words[:-1] if w.group() != "&" and _zipf(w.group()) < COMMON_ZIPF]
        if rare and rare[0].start() > 0:
            s += rare[0].start()
        spans.append(Span(s, m.end(), "COMPANY", text[s:m.end()], "heuristic"))
    for m in CODENAME.finditer(text):
        spans.append(Span(m.start(), m.end(), "OTHER", m.group(), "heuristic"))
    for m in NAME_BEFORE_EMAIL.finditer(text):
        spans.append(Span(m.start(1), m.end(1), "PERSON", m.group(1), "heuristic"))
    for m in SIGNATURE.finditer(text):
        spans.append(Span(m.start(1), m.end(1), "PERSON", m.group(1), "heuristic"))
    spans += detect_rare_proper(text)
    return spans


# A run of 1–4 capitalized words on one line ("Priyanka Venkataraman-Shah", "Zoë Ångström-Okafor")
_CAP_RUN = re.compile(r"(?<![\w@.])[A-ZÀ-ÖØ-Þ][\w'’\-]+(?:[ \t]+[A-ZÀ-ÖØ-Þ][\w'’\-]+){0,3}")
_STARTERS = {"ask", "tell", "call", "email", "contact", "please", "the", "a", "an", "our", "your",
             "their", "his", "her", "its", "this", "that", "these", "those", "if", "when", "dear",
             "hi", "hello", "thanks", "per", "from", "to", "cc", "and", "but", "or", "so", "only",
             "also", "then", "send", "have", "let", "see", "note", "meet", "with", "for", "by",
             "at", "in", "on", "after", "before", "attn", "re", "fwd", "via", "where", "while"}
RARE_ZIPF = 2.5     # rarer than ~1 per 3 million words: almost always a proper name


def detect_rare_proper(text: str) -> list[Span]:
    """Model-free recall backstop: a capitalized word that is *rare* in English is very likely a
    name. Flag the capitalized run containing it. Catches names the local LLM skips on a given
    run and spaCy misses (e.g. "Priyanka Venkataraman-Shah"). Typed PERSON for 2–3-word runs
    without a company suffix, otherwise OTHER."""
    spans = []
    for m in _CAP_RUN.finditer(text):
        words = list(re.finditer(r"[^\W\d_][\w'’\-]*", m.group()))
        if not any(_zipf(re.sub(r"['’]s$", "", w.group())) < RARE_ZIPF for w in words):
            continue
        # drop leading sentence-starter words ("Ask Priyanka …") — a fixed list, never a frequency
        # cut-off, because many first names are common words too ("Jonathan", "David", "Will")
        while len(words) > 1 and words[0].group().lower() in _STARTERS:
            words.pop(0)
        start = m.start() + words[0].start()
        words = [w.group() for w in words]
        corp = re.search(r"\b(?:Inc|LLC|Ltd|Corp|Co|Group|Holdings|Partners|Systems|Ventures|Bank|"
                         r"Capital|Foods|Freight|Logistics|Software|Services|Analytics)\b", m.group())
        typ = "COMPANY" if corp else ("PERSON" if 2 <= len(words) <= 3 else "OTHER")
        spans.append(Span(start, m.end(), typ, text[start:m.end()], "rare"))
    return spans


# ---------------------------------------------------------------- entry

def detect(text: str, use_llm: bool = True) -> Layer2Result:
    res = Layer2Result()
    if use_llm:
        ok, msg = ollama_available()
        if ok:
            try:
                res.spans += detect_llm(text, res.notes)
                res.active.append(msg)
                res.llm_ok = True
            except Exception as exc:  # degrade, never crash the airlock
                res.notes.append(f"Local LLM pass failed ({exc}); continuing with NER + heuristics.")
        else:
            res.notes.append(msg + " — Layer 2 is using spaCy NER + heuristics only.")
    try:
        res.spans += detect_ner(text)
        res.active.append("spaCy NER")
    except Exception as exc:
        res.notes.append(f"spaCy unavailable ({exc}).")
    res.spans += detect_heuristic(text)
    res.active.append("heuristics")
    return res
