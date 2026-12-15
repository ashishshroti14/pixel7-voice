"""Eval scoring and Section 5.3 gate evaluator for Pixel 7 Pro ASR bake-off."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import jiwer


_PUNCT_RE = re.compile(r"[.,?!;:\-\"']")


def normalize_for_wer(text: str) -> str:
    """Normalize transcript for fair case/punctuation-insensitive WER."""
    t = text.lower().strip()
    t = re.sub(r"[^a-z0-9'\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def punctuation_f1(ref: str, hyp: str) -> float:
    """Simple bag-of-punctuation F1 (periods, commas, question/exclamation marks)."""
    ref_p = re.findall(r"[.,?!]", ref)
    hyp_p = re.findall(r"[.,?!]", hyp)
    if not ref_p and not hyp_p:
        return 1.0
    if not ref_p or not hyp_p:
        return 0.0
    ref_counts: dict[str, int] = {}
    hyp_counts: dict[str, int] = {}
    for ch in ref_p:
        ref_counts[ch] = ref_counts.get(ch, 0) + 1
    for ch in hyp_p:
        hyp_counts[ch] = hyp_counts.get(ch, 0) + 1
    tp = sum(min(ref_counts.get(k, 0), hyp_counts.get(k, 0)) for k in set(ref_counts) | set(hyp_counts))
    prec = tp / len(hyp_p)
    rec = tp / len(ref_p)
    return 0.0 if (prec + rec) == 0 else (2.0 * prec * rec) / (prec + rec)


def score_run(manifest_items: list[dict[str, Any]], results: dict[str, Any]) -> dict[str, Any]:
    """Score a single model/backend benchmark result JSON against the eval manifest."""
    preds_by_id = {item["id"]: item for item in results.get("clips", [])}

    bucket_refs: dict[str, list[str]] = {}
    bucket_hyps: dict[str, list[str]] = {}
    punct_scores: list[float] = []
    silence_hallucinations: list[str] = []

    for m in manifest_items:
        cid = m["id"]
        bucket = m["bucket"]
        if cid not in preds_by_id:
            continue
        hyp_raw = str(preds_by_id[cid].get("text", "")).strip()
        ref_raw = str(m.get("reference", "")).strip()

        if bucket == "silence":
            if normalize_for_wer(hyp_raw):
                silence_hallucinations.append(hyp_raw)
            continue
        if bucket == "thermal":
            continue

        ref_n = normalize_for_wer(ref_raw)
        hyp_n = normalize_for_wer(hyp_raw)
        bucket_refs.setdefault(bucket, []).append(ref_n)
        bucket_hyps.setdefault(bucket, []).append(hyp_n)
        if re.search(r"[.,?!]", ref_raw):
            punct_scores.append(punctuation_f1(ref_raw, hyp_raw))

    bucket_wer: dict[str, float] = {}
    for b, refs in bucket_refs.items():
        hyps = bucket_hyps[b]
        bucket_wer[b] = float(jiwer.wer(refs, hyps)) * 100.0

    all_refs = [r for rs in bucket_refs.values() for r in rs]
    all_hyps = [h for hs in bucket_hyps.values() for h in hs]
    overall_wer = float(jiwer.wer(all_refs, all_hyps)) * 100.0 if all_refs else 100.0

    # Section 5.3 weighted score: 50% (real human + Indian English) + 50% (general/tech/noisy)
    human_buckets = [b for b in ("human_clean", "human_other", "indian_en") if b in bucket_wer]
    other_buckets = [b for b in ("tech_tts", "noisy") if b in bucket_wer]
    human_wer = sum(bucket_wer[b] for b in human_buckets) / len(human_buckets) if human_buckets else overall_wer
    other_wer = sum(bucket_wer[b] for b in other_buckets) / len(other_buckets) if other_buckets else overall_wer
    combined_wer = 0.5 * human_wer + 0.5 * other_wer

    metrics = results.get("summary", {})
    streaming_mode = bool(results.get("is_streaming", True))
    chunk_p95_ms = float(metrics.get("chunk_p95_ms", 9999.0))
    final_ms = float(metrics.get("finalization_p50_ms", 9999.0))
    ttfw_ms = float(metrics.get("ttfw_p50_ms", 9999.0))
    rtf = float(metrics.get("rtf", 99.0))
    peak_rss_mb = float(metrics.get("peak_rss_mb", 9999.0))
    thermal_slowdown_pct = float(metrics.get("thermal_slowdown_pct", 0.0))

    latency_ok = (chunk_p95_ms <= 100.0 if streaming_mode else final_ms <= 250.0) and (rtf <= 0.35)
    thermal_ok = thermal_slowdown_pct <= 15.0
    ram_primary_ok = peak_rss_mb <= 450.0
    ram_exception_eligible = (450.0 < peak_rss_mb <= 700.0)
    silence_ok = len(silence_hallucinations) == 0

    return {
        "model": results.get("model", "unknown"),
        "backend": results.get("backend", "unknown"),
        "is_streaming": streaming_mode,
        "has_punctuation": bool(results.get("has_punctuation", True)),
        "overall_wer_pct": round(overall_wer, 2),
        "human_indian_wer_pct": round(human_wer, 2),
        "tech_noisy_wer_pct": round(other_wer, 2),
        "combined_wer_pct": round(combined_wer, 2),
        "bucket_wer_pct": {k: round(v, 2) for k, v in sorted(bucket_wer.items())},
        "punctuation_f1": round(sum(punct_scores) / len(punct_scores), 3) if punct_scores else 0.0,
        "ttfw_p50_ms": round(ttfw_ms, 1),
        "chunk_p50_ms": round(float(metrics.get("chunk_p50_ms", 0.0)), 1),
        "chunk_p95_ms": round(chunk_p95_ms, 1),
        "finalization_p50_ms": round(final_ms, 1),
        "rtf": round(rtf, 4),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "thermal_slowdown_pct": round(thermal_slowdown_pct, 1),
        "silence_hallucinations": silence_hallucinations,
        "gates": {
            "latency_ok": latency_ok,
            "thermal_ok": thermal_ok,
            "ram_primary_ok": ram_primary_ok,
            "ram_exception_eligible": ram_exception_eligible,
            "silence_ok": silence_ok,
            "passes_primary": latency_ok and thermal_ok and ram_primary_ok and silence_ok,
        },
    }


def select_winner(scored_runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Apply Section 5.3 selection & accuracy-exception rules."""
    primary = [r for r in scored_runs if r["gates"]["passes_primary"] and r["has_punctuation"]]
    if not primary:
        # Relax punctuation or primary RAM if nothing passed strictly
        primary = [r for r in scored_runs if r["gates"]["passes_primary"]]
    if not primary:
        return None

    def sort_key(r: dict[str, Any]) -> tuple[float, int, float]:
        # Primary: combined WER, tie-break within 0.5% handled below
        return (r["combined_wer_pct"], 0 if r["is_streaming"] else 1, r["ttfw_p50_ms"])

    primary.sort(key=sort_key)
    best = primary[0]
    # Tie-break within 0.5% combined WER in favor of true streaming + lower TTFW
    close = [r for r in primary if (r["combined_wer_pct"] - best["combined_wer_pct"]) <= 0.5]
    close.sort(key=lambda r: (0 if r["is_streaming"] else 1, r["ttfw_p50_ms"], r["combined_wer_pct"]))
    best = close[0]

    # Accuracy-exception check (450-700 MB RSS beating best by >= 1.5% on human+Indian English)
    exceptions = [
        r for r in scored_runs
        if r["gates"]["latency_ok"]
        and r["gates"]["thermal_ok"]
        and r["gates"]["silence_ok"]
        and r["gates"]["ram_exception_eligible"]
        and r["has_punctuation"]
        and (best["human_indian_wer_pct"] - r["human_indian_wer_pct"]) >= 1.5
    ]
    if exceptions:
        exceptions.sort(key=lambda r: (r["human_indian_wer_pct"], r["ttfw_p50_ms"]))
        return exceptions[0]
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--results", required=True, nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    manifest = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    scored = [score_run(manifest, json.loads(p.read_text(encoding="utf-8"))) for p in args.results]
    winner = select_winner(scored)
    report = {"runs": scored, "winner": winner["model"] if winner else None, "winner_backend": winner["backend"] if winner else None}
    out_txt = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(out_txt, encoding="utf-8")
    print(out_txt)


if __name__ == "__main__":
    main()
