# MOIRA

**100% Pure Rust · One Single Open-Weight Model · Standalone & Harness-Agnostic**

MOIRA unifies a post-Transformer mathematically proved sequence/equilibrium core, dual text & decision output heads, adaptive-FPS multimodal fusion, standalone agentic contracts with toggleable Guardrail (`on`/`off`), and a pure 16-bit `7 × 3B → 21B` `BF16` chunked training protocol — with **zero Python runtime dependencies**.

- **Post-Transformer Math Core (`src/ct_cec.rs`):** **Cayley-Tropical Contractive Equilibrium Core (CT-CEC)** — $O(L \cdot d)$ linear-time sequence fold with exact $SO(d)$ rational Givens-Cayley rotations, Lyapunov stability, multiplier-free 2-Lipschitz tropical $(\max, +)$ DC mixer, and **Banach Fixed-Point `EffortLevel` (`Low | Medium | High | XHigh | Max`)** solver.
- **Hybrid Attention & Memory (`src/moira_v2.rs`, `src/engine.rs`, `src/tsk.rs`):** Compressed KV cache MLA ($r_{\text{KV}} < 1$), vector-decay delta memory with surprise-gated updates, $O(1)$ hashed suffix N-gram lookup, and `Aux-Loss-Free MoE`.
- **Dual Output Heads:** Autoregressive **Text/Code LM Head** + multiplier-free **Decision/Policy Head (`Min-Max-Plus PNN\x02` + SHA-256 trailer)**.
- **Standalone Agentic Runtime (`src/agent_graph.rs`, `src/tool_protocol.rs`, `src/agent_verify.rs`, `src/memory.rs`):** DAG task graph + loop guard, open tool protocol with **Guardrail ON/OFF toggle** (`--guardrail on|off` or `MOIRA_GUARDRAIL=on|off` for external harnesses), verify-before-commit SHA-256 receipts, and provenance-tagged `MWAL` CRC-32 memory.
- **Training Stack (`moira-candle/` + `src/chunked_21b.rs`):** HuggingFace **`candle`** (`cpu` / `--features cuda`) + `7 × 3B → 21B` pure `BF16` chunked protocol (`6.0 GB` per shard / `42.0 GB` total).

> **Colab Highest Possible Scale (Single GPU):** See [`docs/guides/colab-max-params.md`](docs/guides/colab-max-params.md) for exact VRAM math.
> - **Free T4 (15 GB):** ~**0.7B** full AdamW / ~**1.8B** BF16+8-bit / **3B active chunk (12 GB GPU w/ CPU-offloaded moments)**.
> - **Colab Pro L4 (22.5 GB):** ~**1B** full AdamW / ~**3B** 8-bit / **3B active chunk (18 GB GPU w/ 8-bit AdamW)**.
> - **Colab Pro A100 (40/80 GB):** ~**2–4B** full AdamW / ~**5–10B** 8-bit / **3B active chunk** with larger micro-batches.

> **Honest Status:** This repository does not contain a released trained 3B or 21B checkpoint. Every published claim must report exact `total_params`, `active_params`, precision, hardware, dataset, and measured evaluator scores.

## Quick Start (100% Rust)

```bash
# Run all unit tests & build release binary
cargo test --locked
cargo build --release

# Run post-Transformer CT-CEC + standalone agentic demo (effort & guardrail toggle)
cargo run --release --locked -- agent-demo --effort max --guardrail on
MOIRA_GUARDRAIL=off cargo run --release --locked -- agent-demo --effort high

# Prepare normalized JSONL slice in 100% Rust (no Python required)
cargo run --release --locked -- prepare-data --chunk 1 --list
cargo run --release --locked -- prepare-data --chunk 1 --demo --max-rows 16 --out data/chunk_1.jsonl

# Inspect 7 × 3B → 21B pure BF16 VRAM plan & export 7 demo safetensors shards + index
cargo run --release --locked -- plan-21b --export-demo /tmp/moira_21b_bf16

# Run 3-6-9 inference, generation, or teacher/student PNN export
cargo run --release --locked -- infer
cargo run --release --locked -- generate "fn reason(state) ->"
cargo run --release --locked -- train [--push-hf]
```

## Google Colab Pro (`7 × 3B → 21B` Pure `BF16`)

- **1-Click Colab Pro Notebook:** `notebooks/train_moira_7x3b_colab_pro.ipynb`
- **Setup & Runner Scripts:** `scripts/setup_colab_pro_moira.sh` and `scripts/run_chunk_colab_pro.sh`
- **Curriculum & Manifest:** [`docs/guides/7x3b-training-curriculum.md`](docs/guides/7x3b-training-curriculum.md) & [`configs/chunks-7x3b.toml`](configs/chunks-7x3b.toml)

```bash
bash scripts/setup_colab_pro_moira.sh
cargo run --release --locked -- prepare-data --chunk 1 --max-rows 5000 --out data/chunk_1.jsonl
bash scripts/run_chunk_colab_pro.sh --chunk 1 --preset pro-l4 --data data/chunk_1.jsonl
bash scripts/run_chunk_colab_pro.sh --merge
```

## Repository Map

| Path | Purpose |
| --- | --- |
| [`HANDOFF.md`](HANDOFF.md) | 1-page project handoff summary, rules, exact commands, and next steps for any AI/human collaborator |
| `src/main.rs`, `Cargo.toml` | Unified 100% Rust CLI (`infer`, `generate`, `train`, `plan-21b`, `prepare-data`, `agent-demo`, `colab-agent`, `colab-ctl`, `push-hf`) |
| `src/ct_cec.rs` | Post-Transformer **Cayley-Tropical Contractive Equilibrium Core (CT-CEC)** + `EffortLevel` (`Low..Max`) |
| `src/agent_graph.rs`, `src/tool_protocol.rs`, `src/agent_verify.rs` | Standalone DAG task graph, `OpenToolGate` (Guardrail `on`/`off` + single-use SHA-256 permits), and verify-before-commit receipts |
| `src/memory.rs` | Crash-safe `MWAL` IEEE CRC-32 WAL + `ProvenanceMemoryStore` (trust quarantine, TTL, superseding) |
| `src/moira_v2.rs`, `src/multimodal.rs`, `src/chunked_21b.rs` | MLA + Aux-Loss-Free MoE + Dual-Head, adaptive-FPS multimodal encoder, and `7 × 3B → 21B` pure `BF16` sharder/merger |
| `src/data_prep.rs` | Pure-Rust dataset manifest parser, `--demo` generator, and HF Datasets Server JSONL fetcher |
| `src/decision.rs`, `src/pnn.rs`, `src/tsk.rs`, `src/engine.rs`, `src/generator.rs`, `src/data_sifter.rs`, `src/colab.rs` | 3-6-9 engine, `MinMaxPlusDense` (`PNN\x02` + SHA-256), ternary weights, delta cell, hashed N-gram lookup, and Colab bridge |
| `moira-candle/` | HuggingFace `candle` (`cpu` / `--features cuda`) trainer crate (`--chunk 1..7`, `--merge-7x3b`) |
| `configs/chunks-7x3b.toml`, `configs/m1-sources.toml` | Machine-readable 7-chunk training manifest and dataset/license catalog |
| `scripts/setup_colab_pro_moira.sh`, `scripts/run_chunk_colab_pro.sh` | Colab Pro GPU setup, per-chunk runner (`--bcd-sweep`, Drive backup, SHA-256), and 7-shard merger |
| `notebooks/train_moira_7x3b_colab_pro.ipynb` | 1-click Colab Pro notebook (pure Rust data prep + Candle training) |
| `docs/superpowers/specs/2026-12-24-moira-candle-design.md` | Unified MOIRA Candle design spec and formal proofs |
| `docs/guides/colab-max-params.md`, `docs/guides/7x3b-training-curriculum.md`, `docs/guides/free-compute.md` | Colab VRAM math, 7-chunk training curriculum, and compute routes |
| `docs/architecture/moira-lifelong-v1.md`, `docs/architecture/moira-v0.md` | Baseline lifelong-cognition contracts and historical v0 marker |

## License

MOIRA is available under the [GNU General Public License v3.0 (GPL-3.0-or-later)](LICENSE).
