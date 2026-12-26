# MOIRA (`FATE-O-SISTERS`) — Project Handoff Guide

Use this file to bring any AI assistant (Gemini app, CLI agent, or human collaborator) up to speed on **MOIRA** in one read.

## 1. Non-Negotiable Project Rules
- **Name:** Always **MOIRA** (never `MOIRA v2`).
- **100% Pure Rust:** Zero Python files remain in this repository (`find . -name "*.py"` = `0`). Do not reintroduce Python/PyTorch scripts.
- **Standalone & Harness-Agnostic:** MOIRA is completely independent of any external host application. Do not couple it to external projects.
- **Original Terminology Only:** Do not attribute MOIRA's architecture to third-party frontier model brand names in docs or specs.
- **Safety & Quality Invariants:**
  - New Rust modules must use `#![forbid(unsafe_code)]`.
  - Keep root `Cargo.lock` untouched unless explicitly adding dependencies.
  - **Honest status:** No trained 3B or 21B checkpoint exists yet; always distinguish verified unit tests / smoke runs from full-scale training.

## 2. Current Architecture (All Merged on `main`)
- **Post-Transformer Math Core (`src/ct_cec.rs`):** **Cayley-Tropical Contractive Equilibrium Core (CT-CEC)** — $O(L \cdot d)$ linear-time sequence fold, exact $SO(d)$ rational Givens-Cayley rotations, Lyapunov stability, 2-Lipschitz multiplier-free tropical $(\max,+)$ DC mixer, and Banach fixed-point `EffortLevel` (`Low | Medium | High | XHigh | Max`).
- **Hybrid Core & Dual Heads (`src/moira_v2.rs`, `src/engine.rs`, `src/tsk.rs`, `src/pnn.rs`, `src/multimodal.rs`):** Compressed KV cache MLA, vector-decay delta memory + surprise gate, hashed N-gram lookup, Aux-Loss-Free MoE, adaptive-FPS multimodal encoder, and dual heads (Text LM + multiplier-free `MinMaxPlusDense` `PNN\x02` with FIPS 180-4 SHA-256 trailer).
- **Standalone Agentic Contracts:**
  - `src/agent_graph.rs` — DAG task graph, Kahn cycle detection, effort-bounded step budget, loop guard, SHA-256 checkpoint digest.
  - `src/tool_protocol.rs` — `OpenToolGate` with **Guardrail ON/OFF** toggle (`--guardrail on|off` or `MOIRA_GUARDRAIL=on|off` for standalone or external harnesses) + single-use SHA-256 bound permits.
  - `src/agent_verify.rs` — Verify-before-commit SHA-256 receipts (`Commit | ReplanWithDelta | RollbackAndAbort`).
  - `src/memory.rs` — Crash-safe `MWAL` IEEE CRC-32 WAL + `ProvenanceMemoryStore` (trust quarantine, TTL expiry, superseding links).
- **Pure-Rust Data Prep & `7 × 3B → 21B` `BF16` Sharding (`src/data_prep.rs`, `src/chunked_21b.rs`):**
  - Manifests: `configs/chunks-7x3b.toml` (all 7 chunks ready, `0` gaps) & `configs/m1-sources.toml`.
  - Mode B default (`Freeze-and-Grow + Cyclic BCD`, zero-stitched `w_res_out = 0x0000`, `6.0 GB` per `BF16` shard / `42.23 GB` total).
- **Production CUDA Trainer (`moira-candle/src/main.rs`):**
  - Sequence-level (`[B, T, D]`) GPU-native CT-CEC blocks, Cosine LR with linear warmup, gradient accumulation (`--grad-accum`), lossless `BF16 → FP32` shard resume (`load_bf16_shard_into_f32_varmap`), step-exact `chunk_k.state.json`, and automatic held-out eval loss.
  - Scales: `--scale smoke | dev | 3b-chunk` (`3b-chunk` = `2.993B`/chunk, `21.12B` total across 7 chunks, `max_seq_len = 2048`).

## 3. Exact Commands
```bash
# Verify root crate (36 unit tests)
cargo fmt --all -- --check && cargo test --locked

# Test CT-CEC + standalone agentic contracts + Guardrail toggle
cargo run --locked -- agent-demo --effort max --guardrail on
MOIRA_GUARDRAIL=off cargo run --locked -- agent-demo --effort high

# Prepare chunk dataset in 100% Rust
cargo run --release --locked -- prepare-data --chunk 1 --list
cargo run --release --locked -- prepare-data --chunk 1 --max-rows 5000 --out data/chunk_1.jsonl

# Train & resume on Colab Pro (L4/A100) or rented 1x H100
bash scripts/setup_colab_pro_moira.sh
bash scripts/run_chunk_colab_pro.sh --chunk 1 --scale 3b-chunk --steps 500 --seq-len 512 --grad-accum 4 --preset pro-a100 --drive-dir /content/drive/MyDrive/MOIRA_21B_BF16
bash scripts/run_chunk_colab_pro.sh --merge --scale 3b-chunk --drive-dir /content/drive/MyDrive/MOIRA_21B_BF16
# Train pure-Rust Byte-Level BPE tokenizer (3-4x token compression) and evaluate any BF16 shard
cargo run --manifest-path moira-candle/Cargo.toml --release -- --scale 3b-chunk --train-bpe data/chunk_1.jsonl --save-bpe moira_21b_hf/tokenizer.json
cargo run --manifest-path moira-candle/Cargo.toml --release -- --chunk 1 --scale 3b-chunk --tokenizer moira_21b_hf/tokenizer.json --resume-shard moira_21b_hf/model-00001-of-00007.safetensors --eval-only data/chunk_1.jsonl
```

## 4. Next Recommended Steps
1. Run a 10–15 minute smoke test on Colab Pro (`notebooks/train_moira_7x3b_colab_pro.ipynb`) with `--scale dev` to verify CUDA throughput, BPE tokenization, and Drive backup.
2. Train Chunks 1→7 over time on Colab Pro / free compute (or fast on a rented `1× H100`) using `--resume-shard` and `--tokenizer moira_21b_hf/tokenizer.json`.
3. After each chunk, run `--eval-only` to record exact perplexity, token accuracy, and decision accuracy before pushing shards to Hugging Face Hub.
