# Final Design Spec: MOIRA v2 (`FATE-O-SISTERS`) — Open-Weight Candle-Native Hybrid Attention (MLA) + Dual-Head (Text + Decision) Model

**Status:** Approved & Implemented (branch `feat/moira-v2-architecture-upgrade`) · **Training Framework:** HuggingFace `candle` (`moira-candle/` crate with `cpu` / `cuda` features) · **Export Target:** HuggingFace `safetensors` + `config.json` + `PNN\x02` (drop-in for `AGENT-PANDORA` and open-source harnesses).

## 1. Unified Architecture Summary
- **Hybrid Attention:** `ThreadLocalAttention` (RoPE local window) + `KnotLandmarkAttention` (global prefix-stable landmarks) + **`MultiHeadLatentAttention` (DeepSeek-V3 MLA KV compression)** + `RWKV-7` vector-decay delta memory with `Titans` surprise gate + `Engram` $O(1)$ hashed suffix N-gram lookup.
- **Dual Output Heads (Single Shared Backbone):**
  - **Text / Code Head (`LM Head`):** Autoregressive vocabulary logits for text, code, and reasoning.
  - **Decision / Policy Head (`MinMaxPlusDense`, `PNN\x02`):** Multiplier-free tropical rational (Difference-of-Convex) routing/safety/approval scores with FIPS 180-4 SHA-256 integrity trailer.
- **27B-Total / Small-Active Sparse Scaling (`3^g` Lineage):** `AuxLossFreeMoeLayer` (dynamic per-expert bias for Top-$K$ routing only; unmodified softmax affinities for gating) + host-RAM offloadable `Engram` table.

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
