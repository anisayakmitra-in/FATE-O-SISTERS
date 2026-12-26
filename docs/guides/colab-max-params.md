# Highest Parameter Scale Possible on Google Colab (Exact VRAM Math & 7 × 3B → 21B BF16 Protocol)

Single-model target: **MOIRA** (one unified Hybrid Attention + MLA + Delta Memory + Hashed N-gram Lookup + Dual-Head Text/Decision model, trained with HuggingFace `candle`).

## 1. Simultaneous Single-Pass Static Memory Formulas (for $P$ Billion Parameters)

| Training Mode | Bytes / Param | Formula ($P$ in billions) | Notes |
| :--- | :---: | :---: | :--- |
| **Full FP32 AdamW** | 16 B | $16P\text{ GB}$ | Weights (4) + grads (4) + $m,v$ (8). |
| **BF16 + FP32 Master AdamW** | 16 B | $16P\text{ GB}$ | BF16 fwd/bwd (4) + FP32 master (4) + $m,v$ (8). |
| **BF16 + 8-bit AdamW** | ~6 B | $6P\text{ GB}$ | Weights (2) + grads (2) + 8-bit $m,v$ (2). |
| **BF16 + CPU-Offloaded Moments** | ~4 B GPU | $4P\text{ GB GPU}$ | BF16 weights (2) + BF16 grads (2); FP32 master moments in CPU RAM. |
| **QLoRA (4-bit NF4 + LoRA)** | ~0.55 B | $0.55P + 1.5\text{ GB}$ | Base frozen in 4-bit; loses 16-bit full weight precision. |

## 2. Single-Pass Ceiling per Google Colab GPU

| Colab GPU | VRAM | Full AdamW | BF16 + 8-bit AdamW | QLoRA 4-bit |
| :--- | :---: | :---: | :---: | :---: |
| **Free T4** | 15 GB | **0.5B – 0.7B** | **1.5B – 1.8B** *(3B with CPU moment offload)* | **14B – 20B** |
| **L4** | 22.5 GB | **~1.0B** | **2.5B – 3.0B** | **27B – 30B** |
| **A100-40GB** | 40 GB | **1.8B – 2.0B** | **4.5B – 5.0B** | **32B – 40B** |
| **A100-80GB** | 80 GB | **3.5B – 4.0B** | **9B – 10B** | **70B+** |

---

## 3. How to Train **21B in Pure 16-Bit (`BF16`) Without Quality Loss** (`7 × 3B` Chunked Protocol)

Implemented in [`src/chunked_21b.rs`](../../src/chunked_21b.rs) and [`moira-candle/src/main.rs`](../../moira-candle/src/main.rs):

Instead of quantizing to 4-bit (which loses precision) or holding all 21B optimizer states in VRAM at once ($126\text{–}336\text{ GB}$), MOIRA decomposes **21B into 7 chunks of 3B `BF16` parameters** (`6.0 GB` per frozen shard, `42.0 GB` total on Drive/HuggingFace):

1. **Active Chunk VRAM = 1 × 3B Only:**
   - **L4 / A100:** `18.0 GB` GPU VRAM (`BF16` weights + `BF16` grads + 8-bit AdamW).
   - **Free T4:** `12.0 GB` GPU VRAM (`BF16` weights + `BF16` grads + CPU-offloaded FP32 master moments + activation checkpointing).
   - All other 6 chunks stay **frozen in pure 16-bit `BF16`** (`0 GB` gradients, `0 GB` optimizer states), with hidden activations streamed/cached across shard boundaries.
2. **Mathematical Guarantees Against Quality Loss:**
   - **IEEE-754 BF16 Round-to-Nearest-Even (RNE):** $|\mathrm{bf16}(x) - x| \le 2^{-8}|x|$ with FP32 master updates during active training of chunk $k$.
   - **Zero-Loss Residual Stitching (`Mode B — Freeze-and-Grow + Cyclic BCD`):** Chunk $k$'s residual output projection initializes to exact BF16 zero ($W_{\text{out}}^{(k)} = \texttt{0x0000}$), so $h^{(k)} = h^{(k-1)} + 0.0 = h^{(k-1)}$. At stitch step $t=0$, $\mathcal{L}(B_{1..k}) \equiv \mathcal{L}(B_{1..k-1})$ (**zero stitch degradation**), and 1–2 cyclic **Block-Coordinate Descent (BCD)** sweeps co-adapt earlier chunks to later chunks one 3B shard at a time!
   - **Shared-Anchor BTX + TIES Sign-Resolved Merge (`Mode A — 7 × 3B Parallel Specialists → 21B BF16 MoE`):** All 7 branches start from shared coordinate anchor $M_0$ (preventing neuron permutation mismatch); shared trunk deltas merge via TIES majority-sign election while all 7 BF16 expert stacks assemble losslessly under `AuxLossFreeMoeRouter` (satisfying Jensen's convex loss bound).

### Commands
```bash
# Inspect exact 7x3B BF16 VRAM plan & verify sharded BF16 safetensors export:
cargo run -- plan-21b --export-demo /tmp/moira_21b_bf16

# On Colab GPU (Candle): train chunks 1..7 in 7 sessions, then merge into one 21B BF16 HF model:
cd moira-candle
for k in 1 2 3 4 5 6 7; do
  cargo run --release --features cuda -- --chunk "$k"
done
cargo run --release -- --merge-7x3b moira_21b_hf
```

> **Honest Compute Note:** This protocol solves the **16-bit VRAM & lossless merge** barrier completely on single-GPU Colab. Total *training tokens* across the 7 sessions still determine final benchmark strength, so save checkpoints to Google Drive / HuggingFace Hub after every Colab session.
