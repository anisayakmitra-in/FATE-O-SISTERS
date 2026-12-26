#!/usr/bin/env python3
# Copyright (C) 2026 ANISAYAK MITRA
# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare normalized JSONL training slices for MOIRA's 7 x 3B -> 21B BF16 chunks.

Reads `research/configs/chunks-7x3b.toml` and `research/configs/m1-sources.toml`.
Supports:
  - `--list`            Print exact datasets, licenses, and eval holdouts for `--chunk 1..7`.
  - `--demo`            Write a tiny local smoke-test JSONL slice (no network downloads).
  - `--max-rows N`      Stream up to N rows from Hugging Face datasets into `--out`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_TOML = REPO_ROOT / "research" / "configs" / "chunks-7x3b.toml"
SOURCES_TOML = REPO_ROOT / "research" / "configs" / "m1-sources.toml"

TEXT_FIELDS = ("text", "content", "problem", "question", "instruction", "prompt")
ANSWER_FIELDS = ("generated_solution", "solution", "answer", "response", "completion", "output")


def load_catalog() -> tuple[dict[int, dict[str, Any]], dict[str, dict[str, Any]]]:
    chunks_cfg = tomllib.loads(CHUNKS_TOML.read_text(encoding="utf-8"))
    sources_cfg = tomllib.loads(SOURCES_TOML.read_text(encoding="utf-8"))
    chunks = {int(c["chunk_id"]): c for c in chunks_cfg["chunks"]}
    sources = {str(s["source_id"]): s for s in sources_cfg["sources"]}
    return chunks, sources


def normalize_row(row: dict[str, Any], source_id: str, chunk_id: int) -> dict[str, Any] | None:
    prompt = next((str(row[k]).strip() for k in TEXT_FIELDS if row.get(k)), "")
    answer = next((str(row[k]).strip() for k in ANSWER_FIELDS if row.get(k)), "")
    if not prompt and not answer:
        return None
    if chunk_id == 4:
        # Standalone MOIRA agentic trajectory contract: plan -> tool -> verify -> finish
        text = json.dumps(
            {
                "phase": "plan_tool_verify_finish",
                "effort": "high",
                "goal": prompt,
                "action": answer,
                "verify_before_commit": True,
            },
            ensure_ascii=False,
        )
    else:
        text = f"{prompt}\n{answer}".strip() if (prompt and answer) else (prompt or answer)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return {
        "source_id": source_id,
        "chunk_id": chunk_id,
        "text": text,
        "decision_label": 0 if chunk_id != 4 else 1,
        "sha256_prefix": digest,
    }


def write_demo_jsonl(chunk: dict[str, Any], out_path: Path, count: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cid = int(chunk["chunk_id"])
    domain = chunk["domain"]
    with out_path.open("w", encoding="utf-8") as fh:
        for i in range(count):
            text = f"[DEMO {domain} #{i}] input_step={i} -> verified_target={i * 3 + cid}"
            rec = {
                "source_id": "local-demo-fixture",
                "chunk_id": cid,
                "text": text,
                "decision_label": i % 3,
                "sha256_prefix": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[OK] Wrote {count} demo JSONL rows for chunk {cid}/7 ({domain}) to {out_path}")


def stream_hf_chunk(
    chunk: dict[str, Any],
    sources: dict[str, dict[str, Any]],
    out_path: Path,
    max_rows: int,
) -> None:
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "ERROR: `datasets` package not installed. Run `pip install datasets` or pass `--demo`."
        ) from exc

    cid = int(chunk["chunk_id"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    hf_sources = [
        sources[sid]
        for sid in chunk["sources"]
        if sid in sources and sources[sid].get("kind") == "hf-dataset"
    ]
    if not hf_sources:
        raise SystemExit(f"ERROR: No hf-dataset sources cataloged for chunk {cid}.")
    per_source = max(1, max_rows // len(hf_sources))

    with out_path.open("w", encoding="utf-8") as fh:
        for src in hf_sources:
            uri = str(src["uri"]).removeprefix("hf://datasets/")
            sid = str(src["source_id"])
            cfg = src.get("config") or None
            split = src.get("split") or "train"
            print(f"[stream] chunk {cid}/7 <- {uri} (config={cfg}, split={split}, limit={per_source})")
            try:
                ds = load_dataset(uri, cfg, split=split, streaming=True)
                count = 0
                for row in ds:
                    rec = normalize_row(dict(row), sid, cid)
                    if rec is None:
                        continue
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    count += 1
                    written += 1
                    if count >= per_source or written >= max_rows:
                        break
                print(f"[OK] {sid}: wrote {count} rows")
            except Exception as exc:  # noqa: BLE001
                print(f"[WARN] Skipping {sid} ({exc}); verify HF auth/terms if gated.", file=sys.stderr)
            if written >= max_rows:
                break

    print(f"[DONE] Wrote {written} normalized rows to {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare JSONL slices for MOIRA 7x3B chunks.")
    parser.add_argument("--chunk", type=int, required=True, choices=range(1, 8))
    parser.add_argument("--list", action="store_true", help="List chunk sources and licenses.")
    parser.add_argument("--demo", action="store_true", help="Write tiny offline demo JSONL.")
    parser.add_argument("--max-rows", type=int, default=1000, help="Max rows when streaming HF.")
    parser.add_argument("--out", type=Path, default=None, help="Output JSONL path.")
    args = parser.parse_args()

    chunks, sources = load_catalog()
    chunk = chunks[args.chunk]

    if args.list:
        print(f"Chunk {args.chunk}/7: {chunk['domain']}")
        print(f"  Role        : {chunk['role']}")
        print(f"  Shard       : {chunk['shard_file']}")
        print(f"  Loss        : {chunk['loss_type']}")
        print("  Sources     :")
        for sid in chunk["sources"]:
            s = sources.get(sid, {})
            print(f"    - {sid} ({s.get('license', 'unknown')}, verified={s.get('license_verified', False)})")
        if chunk["eval_holdouts"]:
            print(f"  Eval holdout: {', '.join(chunk['eval_holdouts'])}")
        return 0

    out_path = args.out or (REPO_ROOT / "data" / f"chunk_{args.chunk}.jsonl")
    if args.demo:
        write_demo_jsonl(chunk, out_path, min(max(args.max_rows, 4), 64))
        return 0

    stream_hf_chunk(chunk, sources, out_path, args.max_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
