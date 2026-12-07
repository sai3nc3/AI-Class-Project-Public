"""Phase 9 — evaluation on synthetic documents.

Metrics
  Leak rate (FN):      gold sensitive occurrences still present in the sanitized payload
                       / total gold sensitive occurrences.               ← most critical
  Over-flag rate (FP): flagged spans that overlap no gold sensitive occurrence
                       / total flagged spans.
  Utility:             (needs ant login or ANTHROPIC_API_KEY) share of expected facts + real names present
                       in the rehydrated Claude answer, plus hallucinated-placeholder count.

Usage:  python eval/run_eval.py [--no-llm] [--cloud]
  --cloud sends the *synthetic* sanitized docs to Claude. Running this command with
  --cloud is the explicit approval; each payload still passes the gate + pre-flight.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from airlock import audit, cloud, cost, gate  # noqa: E402
from airlock.ingest import load_path  # noqa: E402
from airlock.pipeline import analyze, build_payload  # noqa: E402
from airlock.placeholders import rehydrate  # noqa: E402


def occurrences(text: str, needle: str) -> list[tuple[int, int]]:
    # tolerate PDF line wraps: spaces may be newlines, and a line may break right after "-"
    pat = re.escape(needle).replace(r"\ ", r"\s+").replace(r"\-", r"-\s*")
    return [(m.start(), m.end()) for m in re.finditer(rf"(?<!\w){pat}(?!\w)", text, re.IGNORECASE)]


def evaluate(use_llm: bool, use_cloud: bool, only: str | None = None) -> dict:
    labels = json.loads((ROOT / "eval" / "labels.json").read_text(encoding="utf-8"))
    rows, tot = [], {"gold": 0, "leaked": 0, "flagged": 0, "fp": 0, "util_hit": 0, "util_tot": 0, "halluc": 0}
    detectors = set()
    typical = cost.output_ratio_from_log(audit.read_log(50))
    for name, lab in labels.items():
        if name.startswith("_") or (only and only not in name):
            continue
        doc = load_path(ROOT / "eval" / "docs" / name)
        an = analyze(doc, use_llm=use_llm)
        detectors.update(an.layer2_active)
        sanitized, vault, _, final = build_payload(doc.text, an.spans, set(), [])

        gold_occ = [o for g in lab["sensitive"] for o in occurrences(doc.text, g)]
        leaked_items = [g for g in lab["sensitive"] if occurrences(sanitized, g)]
        leaked = sum(len(occurrences(sanitized, g)) for g in lab["sensitive"])
        # "ambiguous": defensible either way (e.g. a bank name used as a venue) — never counted as FP
        amb_occ = [o for g in lab.get("ambiguous", []) for o in occurrences(doc.text, g)]
        fp_spans = [s for s in final
                    if not any(s.start < b and a < s.end for a, b in gold_occ + amb_occ)]

        row = {"doc": name, "gold": len(gold_occ), "leaked": leaked, "leaked_items": leaked_items,
               "flagged": len(final), "fp": len(fp_spans), "fp_items": sorted({s.text for s in fp_spans})}
        # "quasi": identifying descriptions with no name (role + place + date). Not expected to be
        # caught automatically — the onboarding tells the reviewer to look for these. Reported only.
        if lab.get("quasi"):
            row["quasi"] = {q: ("hidden" if not occurrences(sanitized, q) else "still visible")
                            for q in lab["quasi"]}
        est = cloud.estimate_cost(sanitized, lab["task"], typical)
        row.update(est_cost=est.cost_typical, est_cost_max=est.cost_max, est_in=est.input_tokens,
                   est_out=est.output_typical)

        if use_cloud:
            token = gate.approve(sanitized, lab["task"])
            resp = cloud.send(sanitized, lab["task"], token, vault)
            rh = rehydrate(resp.text, vault)
            wanted = lab["facts"] + lab["names_expected"]
            hits = [w for w in wanted if w.casefold() in rh.text.casefold()]
            row.update(util=f"{len(hits)}/{len(wanted)}", halluc=len(rh.unknown) + len(rh.altered),
                       cost=resp.cost_usd, act_in=resp.input_tokens, act_out=resp.output_tokens,
                       missed_facts=[w for w in wanted if w not in hits], truncated=resp.truncated)
            tot["cost"] = tot.get("cost", 0) + resp.cost_usd
            tot["util_hit"] += len(hits)
            tot["util_tot"] += len(wanted)
            tot["halluc"] += row["halluc"]

        for k in ("gold", "leaked", "flagged", "fp"):
            tot[k] += row[k]
        rows.append(row)

    summary = {
        "layer2": sorted(detectors),
        "leak_rate": tot["leaked"] / max(tot["gold"], 1),
        "overflag_rate": tot["fp"] / max(tot["flagged"], 1),
        "utility": (tot["util_hit"] / tot["util_tot"]) if tot["util_tot"] else None,
        "hallucinated_placeholders": tot["halluc"] if use_cloud else None,
        "totals": tot,
    }
    return {"rows": rows, "summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="skip the Ollama pass (NER + heuristics only)")
    ap.add_argument("--cloud", action="store_true", help="also measure utility via Claude")
    ap.add_argument("--only", help="run only docs whose filename contains this text")
    a = ap.parse_args()
    if a.cloud and cloud.provider_name() == "mock":
        print("--cloud needs `ant auth login` or ANTHROPIC_API_KEY; utility would be meaningless on the mock.")
        sys.exit(1)

    res = evaluate(use_llm=not a.no_llm, use_cloud=a.cloud, only=a.only)
    for r in res["rows"]:
        print(f"\n== {r['doc']}  gold={r['gold']} leaked={r['leaked']} flagged={r['flagged']} fp={r['fp']}"
              + (f" utility={r['util']} halluc={r['halluc']}" if "util" in r else ""))
        print(f"   est. cost (local, not sent): ~${r['est_cost']:.4f} likely, ${r['est_cost_max']:.4f} worst case"
              f"  (~{r['est_in']} in / ~{r['est_out']} out tokens)")
        if "cost" in r:
            print(f"   ACTUAL cost=${r['cost']:.4f}  ({r['act_in']} in / {r['act_out']} out tokens)")
            if r.get("truncated"):
                print("   WARNING: answer hit the output-token cap and was cut off")
            if r["missed_facts"]:
                print("   utility misses:", r["missed_facts"])
        if r["leaked_items"]:
            print("   LEAKED:", r["leaked_items"])
        if r["fp_items"]:
            print("   over-flagged:", r["fp_items"])
        for q, status in r.get("quasi", {}).items():
            print(f"   quasi-identifier [{status}]: “{q}”")
    s = res["summary"]
    print("\n================ SUMMARY ================")
    print("Layer 2 detectors :", ", ".join(s["layer2"]))
    print(f"Leak rate (FN)    : {s['leak_rate']:.1%}  ({s['totals']['leaked']}/{s['totals']['gold']} occurrences)")
    print(f"Over-flag rate    : {s['overflag_rate']:.1%}  ({s['totals']['fp']}/{s['totals']['flagged']} spans)")
    if s["utility"] is not None:
        print(f"Utility           : {s['utility']:.1%} of expected facts/names in rehydrated answers; "
              f"{s['hallucinated_placeholders']} hallucinated/altered placeholders")
        print(f"Claude cost       : ${s['totals'].get('cost', 0):.4f} total for this run")
    out = ROOT / "eval" / "results.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
