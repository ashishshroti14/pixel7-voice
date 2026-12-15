"""Export Hugging Face tokenizer.json to simple line-indexed vocab_flat.txt for C++ ort_bench."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def export_vocab_flat(tok_json: Path, out_txt: Path) -> None:
    tok = json.loads(tok_json.read_text(encoding="utf-8"))
    mv = tok.get("model", {}).get("vocab", {})
    max_id = 0
    if isinstance(mv, dict):
        max_id = max(mv.values()) if mv else 0
    elif isinstance(mv, list):
        max_id = len(mv) - 1
    for added in tok.get("added_tokens", []):
        max_id = max(max_id, int(added.get("id", 0)))

    pieces = [""] * (max_id + 1)
    if isinstance(mv, dict):
        for p, idx in mv.items():
            pieces[int(idx)] = p
    elif isinstance(mv, list):
        for idx, item in enumerate(mv):
            pieces[idx] = item[0] if isinstance(item, list) else str(item)
    for added in tok.get("added_tokens", []):
        pieces[int(added["id"])] = str(added.get("content", ""))

    # Sanitize embedded newlines
    lines = [p.replace("\n", "\\n").replace("\r", "") for p in pieces]
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Exported {len(lines)} vocab entries -> {out_txt}")


if __name__ == "__main__":
    export_vocab_flat(Path(sys.argv[1]), Path(sys.argv[2]))
