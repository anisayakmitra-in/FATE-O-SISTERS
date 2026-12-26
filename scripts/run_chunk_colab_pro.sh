#!/usr/bin/env bash
# Copyright (C) 2026 ANISAYAK MITRA
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Run one 3B BF16 chunk of MOIRA (Mode B Freeze-and-Grow + Cyclic BCD) on Google Colab Pro,
# optionally back up the shard + SHA-256 digest to Google Drive, or merge all 7 shards.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/moira_21b_hf"
CANDLE_DIR="${REPO_ROOT}/moira-candle"

CHUNK=""
PRESET=""
SCALE="3b-chunk"
STEPS=""
BATCH_SIZE=""
SEQ_LEN=""
GRAD_ACCUM=""
TOKENIZER_PATH=""
DATA_PATH=""
DRIVE_DIR=""
BCD_SWEEP=0
MERGE_ONLY=0
DRY_RUN=0
USE_CUDA=1

usage() {
  cat <<EOF
Usage:
  bash scripts/run_chunk_colab_pro.sh --chunk <1..7> [--scale smoke|dev|3b-chunk] [--steps <N>] [--batch-size <N>] [--seq-len <N>] [--grad-accum <N>] [--tokenizer <json>] [--preset pro-l4|pro-a100|fallback-t4] [--data <jsonl>] [--bcd-sweep] [--drive-dir <path>] [--cpu] [--dry-run]
  bash scripts/run_chunk_colab_pro.sh --merge [--scale smoke|dev|3b-chunk] [--drive-dir <path>] [--dry-run]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --chunk) CHUNK="${2:-}"; shift 2 ;;
    --scale) SCALE="${2:-}"; shift 2 ;;
    --steps) STEPS="${2:-}"; shift 2 ;;
    --batch-size) BATCH_SIZE="${2:-}"; shift 2 ;;
    --seq-len) SEQ_LEN="${2:-}"; shift 2 ;;
    --grad-accum) GRAD_ACCUM="${2:-}"; shift 2 ;;
    --tokenizer) TOKENIZER_PATH="${2:-}"; shift 2 ;;
    --preset) PRESET="${2:-}"; shift 2 ;;
    --data) DATA_PATH="${2:-}"; shift 2 ;;
    --drive-dir) DRIVE_DIR="${2:-}"; shift 2 ;;
    --bcd-sweep) BCD_SWEEP=1; shift ;;
    --merge) MERGE_ONLY=1; shift ;;
    --cpu) USE_CUDA=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

FEATURES_ARGS=()
if [[ "$USE_CUDA" -eq 1 ]]; then
  FEATURES_ARGS=(--features cuda)
fi

if [[ "$MERGE_ONLY" -eq 1 ]]; then
  CMD=(cargo run --release "${FEATURES_ARGS[@]}" -- --scale "$SCALE" --merge-7x3b "$OUT_DIR")
  echo "Merge command: (cd $CANDLE_DIR && ${CMD[*]})"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    (cd "$CANDLE_DIR" && "${CMD[@]}")
    if [[ -n "$DRIVE_DIR" ]]; then
      mkdir -p "$DRIVE_DIR"
      cp -f "$OUT_DIR/model.safetensors.index.json" "$DRIVE_DIR/"
      echo "[OK] Copied model.safetensors.index.json to $DRIVE_DIR"
    fi
  fi
  exit 0
fi

if [[ -z "$CHUNK" || ! "$CHUNK" =~ ^[1-7]$ ]]; then
  echo "ERROR: --chunk must be an integer between 1 and 7." >&2
  usage >&2
  exit 2
fi

if [[ -z "$PRESET" ]]; then
  PRESET="pro-l4"
  if command -v nvidia-smi >/dev/null 2>&1; then
    VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 || echo 0)"
    if [[ "$VRAM_MB" -ge 38000 ]]; then
      PRESET="pro-a100"
    elif [[ "$VRAM_MB" -lt 20000 ]]; then
      PRESET="fallback-t4"
    fi
  fi
fi

case "$PRESET" in
  pro-l4|pro-a100|fallback-t4) ;;
  *) echo "ERROR: Invalid --preset '$PRESET' (expected pro-l4 | pro-a100 | fallback-t4)." >&2; exit 2 ;;
esac

SHARD_NAME="$(printf "model-%05d-of-00007.safetensors" "$CHUNK")"
SHARD_PATH="${OUT_DIR}/${SHARD_NAME}"
STATE_PATH="${OUT_DIR}/chunk_${CHUNK}.state.json"
DEFAULT_TOK="${OUT_DIR}/tokenizer.json"
CMD=(cargo run --release "${FEATURES_ARGS[@]}" -- --chunk "$CHUNK" --scale "$SCALE" --preset "$PRESET")

if [[ -n "$STEPS" ]]; then
  CMD+=(--steps "$STEPS")
fi
if [[ -n "$BATCH_SIZE" ]]; then
  CMD+=(--batch-size "$BATCH_SIZE")
fi
if [[ -n "$SEQ_LEN" ]]; then
  CMD+=(--seq-len "$SEQ_LEN")
fi
if [[ -n "$GRAD_ACCUM" ]]; then
  CMD+=(--grad-accum "$GRAD_ACCUM")
fi
if [[ -z "$TOKENIZER_PATH" && -f "$DEFAULT_TOK" ]]; then
  TOKENIZER_PATH="$DEFAULT_TOK"
fi
if [[ -n "$TOKENIZER_PATH" ]]; then
  CMD+=(--tokenizer "$TOKENIZER_PATH")
fi
if [[ -z "$DATA_PATH" && -f "${REPO_ROOT}/data/chunk_${CHUNK}.jsonl" ]]; then
  DATA_PATH="${REPO_ROOT}/data/chunk_${CHUNK}.jsonl"
fi
if [[ -n "$DATA_PATH" ]]; then
  CMD+=(--data "$DATA_PATH")
fi
if [[ "$BCD_SWEEP" -eq 1 ]]; then
  CMD+=(--bcd-sweep)
  if [[ -f "$SHARD_PATH" ]]; then
    CMD+=(--resume-shard "$SHARD_PATH")
  fi
fi

echo "=== MOIRA Chunk ${CHUNK}/7 (scale=${SCALE}, preset=${PRESET}, bcd_sweep=${BCD_SWEEP}) ==="
echo "Command: (cd $CANDLE_DIR && ${CMD[*]})"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN] Skipping execution."
  exit 0
fi

mkdir -p "$OUT_DIR"
(cd "$CANDLE_DIR" && "${CMD[@]}")

if [[ -f "$SHARD_PATH" ]]; then
  sha256sum "$SHARD_PATH" | tee "${SHARD_PATH}.sha256"
  if [[ -n "$DRIVE_DIR" ]]; then
    mkdir -p "$DRIVE_DIR"
    cp -f "$SHARD_PATH" "${SHARD_PATH}.sha256" "$DRIVE_DIR/"
    if [[ -f "$STATE_PATH" ]]; then
      cp -f "$STATE_PATH" "$DRIVE_DIR/"
    fi
    if [[ -f "$DEFAULT_TOK" ]]; then
      cp -f "$DEFAULT_TOK" "$DRIVE_DIR/"
    fi
    echo "[OK] Backed up ${SHARD_NAME} + SHA-256 + state to ${DRIVE_DIR}"
  fi
fi
