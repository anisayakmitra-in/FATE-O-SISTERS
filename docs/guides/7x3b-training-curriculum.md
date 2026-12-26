# MOIRA `7 × 3B → 21B` Pure `BF16` Training Curriculum & Dataset Guide

Single unified model: **MOIRA** (`21B total`, pure 16-bit `BF16`, `6.0 GB` per shard / `42.0 GB` total).
Machine-readable manifest: [`research/configs/chunks-7x3b.toml`](../../research/configs/chunks-7x3b.toml).

> **Honest Status:** This repository contains no trained 3B or 21B checkpoint yet. The Rust modules verify the `BF16` RNE math, `0x0000` zero-loss residual stitch, cyclic BCD descent, TIES sign-election merge, and 7-shard `.safetensors` export; `moira-candle/` is the HuggingFace `candle` trainer scaffold awaiting real JSONL data runs on Colab Pro.

## 1. Locked Design Decisions

1. **Default Training Mode — `Mode B` (`Freeze-and-Grow + Cyclic BCD`, sequential):**
   - Trains `chunk_1 → chunk_7` in sequence so every higher chunk builds on a stronger latent representation.
   - Each new chunk initializes its residual output projection to exact `BF16` zero (`w_res_out = 0x0000`), guaranteeing **zero stitch loss jump** at step 0 (`L(B_{1..k}) == L(B_{1..k-1})`).
   - Previous chunks stay **frozen in pure `BF16`** (`6.0 GB` disk, `0 GB` gradients, `0 GB` optimizer state).
   - After Chunk 7, run 1–2 low-LR (`0.1×`) **cyclic BCD sweeps** over Chunks 1→7 (one active 3B shard at a time) to co-adapt the whole 21B stack.
   - *Optional alternative (`Mode A` — Shared-Anchor BTX + TIES MoE):* Supported in `src/chunked_21b.rs` (`merge_shared_trunk_ties_bf16`) for parallel domain-specialist experiments.
2. **Primary Hardware Presets — Google Colab Pro (`L4` / `A100`):**
   - **Primary (`L4`, 22.5 GB VRAM):** `BF16` weights + `BF16` grads + **8-bit AdamW** = **`~18.0 GB` GPU VRAM** per active 3B chunk.
   - **Fast (`A100-40GB` / `A100-80GB`):** Same active 3B chunk with larger micro-batches, or full `FP32` master moments + longer context lengths.
   - **Fallback (`Free T4`, 15 GB VRAM):** `BF16` weights + `BF16` grads + **CPU-offloaded `FP32` moments** = **`~12.0 GB` GPU VRAM**.
3. **Chunk 7 Language Scope:**
   - Focuses on **clean, normal coding/decision instruction & dialogue across the top 30 most-used languages** (no skewed single-dialect specialization).

---

## 2. Individual Chunk Plan (`CHUNK_DOMAINS_21B`)

| Chunk | Domain ID | Shard | Individual Role | Existing Datasets (`m1-sources.toml`) | Eval Holdout / Gap |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | `chunk_1_math_formal_logic` | `model-00001-of-00007.safetensors` | Symbolic math, proofs, and step-by-step reasoning foundation (calibrates latent recurrence depth & Gibbs KL exit). | `open-web-math`, `nvidia-openmathinstruct-2`, `deepseek-r1-openr1-math-220k` | Eval: `openai-gsm8k` (`test`) |
| **2** | `chunk_2_systems_rust_code` | `model-00002-of-00007.safetensors` | Code generation, debugging, compiler/type reasoning, and systems engineering (Rust, Python, C, Shell). | `nvidia-opencode-reasoning`, `bigcode-the-stack-smol` (+ 12% Chunk 1 replay) | Eval: `openai-humaneval` (`test`) |
| **3** | `chunk_3_cybersecurity_osint` | `model-00003-of-00007.safetensors` | Defensive security only: CVE/advisory triage, secure-code review, remediation, MITRE ATT&CK mapping, OSINT synthesis. | `github-advisory-database`, `mitre-attack-stix`, `circl-vulnerability-cwe-patch` (+ 10% Chunk 1–2 replay) | Temporal / CVE-ID holdout |
| **4** | `chunk_4_agent_decision_policy` | `model-00004-of-00007.safetensors` | Dual-head agency & safety brain: canonical JSON actions (`speak`/`ask_user`/`use_tool`/`finish`) + `MinMaxPlusDense` (`PNN\x02`) approval/safety head. | `zai-longcite-45k`, `huggingface-smol-smoltalk`, `nous-hermes-function-calling-v1` (+ 8% Chunk 2 replay) | Fixture: `agent-trajectories.manifest.json` |
| **5** | `chunk_5_science_deep_research` | `model-00005-of-00007.safetensors` | Long-context citation-grounded research (MLA KV cache + hashed N-gram lookup), scientific synthesis, graph/time-series/robotics capsules. | `zai-longcite-45k`, `allenai-qasper`, `lerobot-pusht`, `open-graph-benchmark` (+ 10% Chunk 1+4 replay) | Verify per-graph license |
| **6** | `chunk_6_multimodal_vision_video_audio` | `model-00006-of-00007.safetensors` | Image, adaptive-FPS 3D video tubelet, and audio spectrogram fusion on the $\sqrt{d_{\text{model}}}$ RMS sphere + high-res moment re-inspection. | `spawning-pd12m`, `chartqa`, `huggingfacefv-finevideo`, `facebook-voxpopuli`, `google-fleurs`, `polyai-minds14` | Preserve per-row CC licenses |
| **7** | `chunk_7_multilingual_reasoning_dialogue` | `model-00007-of-00007.safetensors` | Integration, instruction-following, and clean coding/decision dialogue across the **top 30 most-used languages** + final cyclic BCD sweep trigger. | `huggingface-smol-smoltalk`, `cohere-aya-dataset`, `google-fleurs`, `polyai-minds14` (+ replay Chunks 1–6) | Filter `aya_dataset` to top 30 langs |

---

## 3. Loss Objectives & Key License Notes

- **Chunks 1, 2, 3, 5, 7 (Text/Code/Research):** Causal LM cross-entropy loss in `BF16` with `FP32` master updates. Chunk 3 optionally prepends `cyber` capsule prefixes; Chunk 5 optionally prepends `graph` / `time-series` / `robotics` capsule prefixes.
- **Chunk 4 (Dual-Head Agent & Decision):**
  $$\mathcal{L} = \mathcal{L}_{\text{LM}}(\text{canonical action bytes only}) + \lambda_{\text{dec}}\,\mathcal{L}_{\text{CE}}(\text{decision\_head}, y_{\text{policy}})$$
  with source/causal visibility masking (bidirectional prompt, causal action tokens). Distill the final decision head to `PNN\x02` + FIPS 180-4 SHA-256 trailer.
- **Chunk 6 (Multimodal):** Stage 6a aligns image/video/audio projections to the $\sqrt{d_{\text{model}}}$ RMS sphere with frozen backbone; Stage 6b tunes Chunk 6 jointly with adaptive-FPS motion-delta tubelet compression.
- **License obligations (preserve in JSONL manifests):**
  - `HuggingFaceM4/ChartQA`: `GPL-3.0` (compatible with MOIRA `GPL-3.0-or-later`; note separately for commercial redistribution).
  - `facebook/voxpopuli`: `CC0-1.0` + European Parliament legal notice.
  - `nvidia/OpenCodeReasoning`, `Spawning/PD12M`, `bigcode/the-stack-smol`, `CIRCL/vulnerability-cwe-patch`, `HuggingFaceFV/finevideo`: preserve per-row/upstream licenses.
  - `NousResearch/hermes-function-calling-v1`: card declares `Apache-2.0`; verify upstream provenance before commercial redistribution.

---

## 4. Colab Pro Automated Setup & Runner Scripts

```bash
# 1. One-time environment setup on a Colab Pro L4/A100 runtime (or open notebooks/train_moira_7x3b_colab_pro.ipynb):
bash scripts/setup_colab_pro_moira.sh

# 2. Prepare normalized JSONL slice for chunk 1 (use --demo for offline smoke testing):
python3 scripts/prepare_chunk_data.py --chunk 1 --max-rows 5000 --out data/chunk_1.jsonl

# 3. Run a single 3B BF16 chunk (automatically backs up shard + SHA-256 to Drive/HF if configured):
bash scripts/run_chunk_colab_pro.sh --chunk 1 --preset pro-l4 --data data/chunk_1.jsonl

# 4. Optional low-LR cyclic BCD consolidation pass:
bash scripts/run_chunk_colab_pro.sh --chunk 1 --preset pro-l4 --bcd-sweep

# 5. Merge all 7 completed BF16 shards into model.safetensors.index.json:
bash scripts/run_chunk_colab_pro.sh --merge
```

> Save each completed `model-0000k-of-00007.safetensors` shard + SHA-256 digest to Google Drive or Hugging Face Hub (`anisayakmitra-in/FATE-O-SISTERS`) immediately after each Colab Pro session.
