"""Automate on-device Pixel 7 Pro ASR bake-off over TLS Wi-Fi ADB and generate Markdown report."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from score_eval import score_run, select_winner

ROOT = Path(__file__).resolve().parent.parent
ADB_HELPER = ROOT / "scripts" / "adb_pixel.ps1"
EVAL_DIR = ROOT / "eval_suite"
RESULTS_DIR = ROOT / "docs" / "benchmarks" / "raw"


def run_ps(args: list[str]) -> str:
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ADB_HELPER)] + args
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return p.stdout


def pixel_shell(script: str) -> str:
    return run_ps(["-ShellCmd", script])


def pixel_push(src: Path, dst: str) -> None:
    print(f"  [push] {src.name} -> {dst}")
    run_ps(["-PushSrc", str(src), "-PushDst", dst])


def pixel_pull(src: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ps(["-PullSrc", src, "-PullDst", str(dst)])


def generate_markdown(scored_runs: list[dict], winner: dict | None, out_md: Path) -> None:
    lines = [
        "# Pixel 7 Pro (Tensor G2) On-Device ASR Bake-Off Report",
        "",
        "Measured directly on **Pixel 7 Pro (`cheetah`, Android 17 / SDK 37)** with all compute threads pinned to `cpu4..7` (2× Cortex-A78 + 2× Cortex-X1, `-march=armv8.2-a+dotprod+fp16`).",
        "",
        "## Summary Results",
        "",
    ]
    for r in scored_runs:
        g = r["gates"]
        status = "PASS (Primary)" if g["passes_primary"] else (
            "PASS (Exception Band)" if (g["latency_ok"] and g["thermal_ok"] and g["silence_ok"] and g["ram_exception_eligible"]) else "FAIL"
        )
        lines.extend([
            f"### {r['model']} — `{r['backend']}` [{status}]",
            f"- **Combined WER:** `{r['combined_wer_pct']}%` (Human+Indian: `{r['human_indian_wer_pct']}%`, Tech+Noisy: `{r['tech_noisy_wer_pct']}%`, Overall: `{r['overall_wer_pct']}%`)",
            f"- **Buckets:** " + ", ".join(f"{k}: `{v}%`" for k, v in r["bucket_wer_pct"].items()),
            f"- **Punctuation F1:** `{r['punctuation_f1']}` | **Silence Hallucinations:** `{len(r['silence_hallucinations'])}`",
            f"- **Latency:** TTFW p50 `{r['ttfw_p50_ms']} ms` | Chunk p50 `{r['chunk_p50_ms']} ms` | Chunk p95 `{r['chunk_p95_ms']} ms` | Finalize p50 `{r['finalization_p50_ms']} ms`",
            f"- **Throughput & Efficiency:** RTF `{r['rtf']}` | Peak RSS `{r['peak_rss_mb']} MB` | 60s Thermal Drift `{r['thermal_slowdown_pct']}%`",
            "",
        ])

    lines.append("## Empirical Winner")
    if winner:
        lines.append(f"- **Selected:** `{winner['model']}` (`{winner['backend']}`) — Combined WER `{winner['combined_wer_pct']}%`, Chunk p95 `{winner['chunk_p95_ms']} ms`, Finalize `{winner['finalization_p50_ms']} ms`, Peak RSS `{winner['peak_rss_mb']} MB`, RTF `{winner['rtf']}`.")
    else:
        lines.append("- No run passed all strict gates; inspect individual gate flags in raw JSON.")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote Markdown report -> {out_md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--report", type=Path, default=ROOT / "docs" / "benchmarks" / "phase1-bakeoff.md")
    args = ap.parse_args()

    manifest = [json.loads(l) for l in (EVAL_DIR / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    json_files = sorted(RESULTS_DIR.glob("*.json"))
    if not json_files:
        print("No result JSON files found yet in", RESULTS_DIR)
        sys.exit(1)

    scored = [score_run(manifest, json.loads(p.read_text(encoding="utf-8"))) for p in json_files]
    winner = select_winner(scored)
    generate_markdown(scored, winner, args.report)
    (RESULTS_DIR.parent / "bakeoff_summary.json").write_text(
        json.dumps({"runs": scored, "winner": winner}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
