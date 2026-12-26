#!/usr/bin/env bash
# Copyright (C) 2026 ANISAYAK MITRA
# SPDX-License-Identifier: GPL-3.0-or-later
#
# One-time setup script for running MOIRA (7 x 3B -> 21B BF16) on Google Colab Pro (L4 / A100).
# Safe to re-run (idempotent). Does NOT handle interactive OAuth tokens — authenticate
# google-colab-cli or Hugging Face Hub (`hf auth login`) separately in your own session.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== MOIRA Colab Pro Setup ==="
echo "Repo root: $REPO_ROOT"

# 1. Detect GPU and recommend MOIRA preset
PRESET="fallback-t4"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 || true)"
  VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 || echo 0)"
  echo "Detected GPU: ${GPU_NAME:-unknown} (${VRAM_MB:-0} MiB VRAM)"
  if [[ "$VRAM_MB" -ge 38000 ]]; then
    PRESET="pro-a100"
  elif [[ "$VRAM_MB" -ge 20000 ]]; then
    PRESET="pro-l4"
  else
    PRESET="fallback-t4"
  fi
else
  echo "WARNING: nvidia-smi not found (CPU-only environment detected)."
fi
echo "Recommended preset: $PRESET"

# 2. Ensure Rust toolchain (cargo / rustc)
if ! command -v cargo >/dev/null 2>&1; then
  echo "Installing Rust toolchain via rustup..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi
rustc --version
cargo --version

# 3. Check CUDA toolkit for candle --features cuda
if command -v nvcc >/dev/null 2>&1; then
  nvcc --version | tail -n1
else
  echo "NOTE: nvcc not found. For GPU Candle builds on Colab Pro, verify CUDA toolkit is on PATH."
fi

# 4. Prepare local working directories for BF16 shards and normalized JSONL data
mkdir -p "$REPO_ROOT/data" "$REPO_ROOT/moira_21b_hf"

# 5. Check optional Python dataset helpers
if command -v python3 >/dev/null 2>&1; then
  python3 -c "import tomllib; print('python3 tomllib: OK')" 2>/dev/null || echo "NOTE: Python <3.11 detected; install tomli if parsing TOML manifests."
fi

# 6. Verify MOIRA root Rust crate compiles & check 7x3B BF16 VRAM plan
echo "Verifying MOIRA 7x3B BF16 VRAM plan..."
cargo run --quiet --locked -- plan-21b

cat <<EOF

=== Setup Complete ===
Next steps:
  1. Verify research/configs/chunks-7x3b.toml and stage normalized JSONL slices into data/chunk_<k>.jsonl
  2. Run a chunk on Colab Pro:
       bash scripts/run_chunk_colab_pro.sh --chunk 1 --preset $PRESET
  3. Back up shards to Google Drive immediately after each session (6.0 GB per BF16 shard).
EOF
