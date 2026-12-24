# Final Design Spec: MOIRA (`FATE-O-SISTERS`) — Open-Weight Candle-Native Hybrid Attention (MLA) + Dual-Head (Text + Decision) Model

**Status:** Approved & Implemented (branch `feat/moira-v2-architecture-upgrade`) · **Training Framework:** HuggingFace `candle` (`moira-candle/` crate scaffold with `cpu` / `cuda` features) · **Export Target:** HuggingFace `safetensors` + `config.json` + `PNN\x02` (drop-in for `AGENT-PANDORA` and open-source harnesses).

## 1. Unified Architecture Summary
- **Hybrid Attention Core (`src/engine.rs`, `src/tsk.rs`, `src/moira_v2.rs`):** `ThreadLocalAttention` (RoPE local window) + `KnotLandmarkAttention` (global prefix-stable landmarks) + **`MultiHeadLatentAttention` (DeepSeek-V3 MLA KV compression)** + `RWKV-7` vector-decay delta memory with `Titans` surprise gate + `Engram` $O(1)$ hashed suffix N-gram lookup.
- **Dual Output Heads (Single Shared Backbone):**
  - **Text / Code Head (`LM Head`):** Autoregressive vocabulary logits for text, code, and reasoning.
  - **Decision / Policy Head (`MinMaxPlusDense`, `PNN\x02`):** Multiplier-free tropical rational (Difference-of-Convex) routing/safety/approval scores with FIPS 180-4 SHA-256 integrity trailer.
- **Multimodal & Adaptive Thinking (`src/multimodal.rs`):**
  - `UnifiedMultimodalEncoder`: Native 2D image patches, adaptive-FPS 3D video tubelets, and 2D audio spectrogram frames projected onto the $\sqrt{d_{\text{model}}}$ RMS sphere.
  - `MythosThinkingController`: Always-on adaptive thinking effort (`Low..Max`) with orchestrator escalation gate and finite compute budget bound.
  - `select_reinspect_moments`: `Voyager`-style density knapsack planner for high-resolution video moment re-inspection.
- **Pure 16-Bit `7 × 3B → 21B` Chunked Training & Merge (`src/chunked_21b.rs`, [`colab-max-params.md`](../../guides/colab-max-params.md)):**
  - Single active 3B chunk in VRAM (`18.0 GB` w/ 8-bit AdamW on L4/A100; `12.0 GB` w/ CPU-offloaded moments on Free T4); remaining 6 chunks stay frozen in pure `BF16` (`6.0 GB` each, `42.0 GB` total).
  - Exports 7 HuggingFace `BF16` `.safetensors` shards plus `model.safetensors.index.json` with per-shard SHA-256 digests.
- **Sparse Scaling (`AuxLossFreeMoeRouter`):** Dynamic per-expert bias for Top-$K$ routing only; unmodified softmax affinities for gating + host-RAM offloadable `Engram` table.

## 2. Formal Mathematical Proofs & Bounds
1. **Non-Commutative Positional Phase Modulation:** $\mathrm{enc}(x)_d = \frac{1}{L}\sum_p e[x_p]_d (1 + 0.5\,\mathrm{PE}_d(p))$.
2. **Huginn Recurrent Depth & Sandwich RMSNorm:** $s_{k+1} = (1-\alpha)\mathrm{RMSNorm}(s_k) + \alpha\mathrm{RMSNorm}(\tanh(W_l s_k + W_{\text{inj}} e))$, uniformly bounded.
3. **Gibbs' Inequality KL Early Exit (Logit Space):** $D_{\mathrm{KL}}(P_k \| P_{k-1}) \ge 0$, equality iff $P_k = P_{k-1}$.
4. **3:6:9 Convex 2-Simplex Mixing:** $\pi = \mathrm{softmax}([\ln 3, \ln 6, \ln 9]) = (\frac{1}{6}, \frac{1}{3}, \frac{1}{2}) \in \Delta^2$.
5. **MLA KV Compression Ratio:** $r_{\text{KV}} = \frac{d_c + d_R}{2 \cdot n_h \cdot d_h} < 1$ (exact low-rank latent cache $[c_t^{KV}; k_t^R]$).
6. **RWKV-7 + Titans Spectral Contraction:** $\rho(\mathrm{diag}(w_t)(I - \beta_t k_t k_t^\top)) \le \max_i w_{t,i} < 1$ for $w_t \in (0,1)^d$, $\|k_t\|_2=1$, $\beta_t \in (0,1)$.
7. **Aux-Loss-Free MoE Simplex Normalization:** Top-$K$ chosen by $s_i + b_i$; weights normalized strictly over unmodified $s_i$ ($\sum_{i \in S} g_i = 1$, $g_i \ge 0$).
8. **BitNet b1.58 Ternary Bound:** $\gamma = \mathrm{mean}(|W|)$, $\tilde{W} = \mathrm{clip}(\mathrm{round}(W/\gamma), -1, 1) \in \{-1, 0, +1\}$.
9. **Min-Max-Plus (`PNN\x02`) Tropical Rational:** DC decomposition + FIPS 180-4 SHA-256 trailer.
10. **MWAL IEEE 802.3 CRC-32:** Polynomial `0xEDB88320` over $\mathbb{F}_2[x]$.
11. **Multimodal RMS Sphere Normalization:** $\|z\|_2 = \sqrt{d_{\text{model}}}$, bounding cross-modal logit magnitudes before fusion.
12. **Adaptive Thinking Finite Budget:** Total loop steps strictly bounded by the selected effort cap (`Low..Max`), ensuring guaranteed termination.
13. **IEEE-754 `BF16` RNE Bound & Zero-Loss Stitch:** $|\mathrm{bf16}(x) - x| \le 2^{-8}|x|$ with exact zero `0x0000` residual output projection (`W_out^(k) = 0`), guaranteeing $\mathcal{L}(B_{1..k}) \equiv \mathcal{L}(B_{1..k-1})$ at stitch step $t=0$.
14. **Cyclic Block-Coordinate Descent (BCD) & TIES Sign-Election:** Monotonic MSE descent across 7 sequential 3B chunks (`Mode B`), and shared-anchor BTX + TIES majority-sign merge for 7 parallel specialists (`Mode A`).
