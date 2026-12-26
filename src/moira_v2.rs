// Copyright (C) 2026 ANISAYAK MITRA
// SPDX-License-Identifier: GPL-3.0-or-later
//
// MOIRA v2 Unified Architecture — Pure-Rust Mathematical Reference & Proofs
// Combines:
//   1. DeepSeek-V3 style Multi-head Latent Attention (`MultiHeadLatentAttention` / MLA)
//      compressing KV cache to `[c_t^{KV}; k_t^R]` with ratio r_KV = (d_c + d_R) / (2 * n_h * d_h) < 1.
//   2. Auxiliary-Loss-Free Sparse MoE Router (`AuxLossFreeMoeRouter`)
//      selecting Top-K experts via `s_i + b_i` while computing simplex-normalized gating weights
//      strictly from unmodified affinities `s_i`.
//   3. Unified Dual-Head Model (`MoiraV2DualHead`):
//      shared Huginn-depth hybrid backbone -> (Text LM logits, Min-Max-Plus PNNv2 policy score).

use crate::pnn::{MinMaxPlusDense, SplitMix64};

/// DeepSeek-V3 style Multi-head Latent Attention (MLA) compressed KV cache layer.
///
/// Formal compression ratio proof:
/// Standard MHA caches `K, V in R^{n_h * d_h}` per token => `2 * n_h * d_h` scalars.
/// MLA caches only `[c_t^{KV}; k_t^R]` => `d_c + d_R` scalars.
/// Thus `r_KV = (d_c + d_R) / (2 * n_h * d_h)`, which is strictly `< 1` whenever `d_c + d_R < 2 * n_h * d_h`.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct MultiHeadLatentAttention {
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub kv_latent_dim: usize, // d_c
    pub rope_dim: usize,      // d_R
    w_q: Vec<f32>,            // [d_model, n_heads * head_dim]
    w_dkv: Vec<f32>,          // [d_model, kv_latent_dim]
    w_kr: Vec<f32>,           // [d_model, rope_dim]
    w_uk: Vec<f32>,           // [kv_latent_dim, n_heads * head_dim]
    w_uv: Vec<f32>,           // [kv_latent_dim, n_heads * head_dim]
    w_o: Vec<f32>,            // [n_heads * head_dim, d_model]
}

/// Compressed latent KV cache entry stored per token during decoding.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct MlaLatentCacheEntry {
    pub c_kv: Vec<f32>, // length = kv_latent_dim (d_c)
    pub k_r: Vec<f32>,  // length = rope_dim (d_R)
}

#[allow(dead_code)]
impl MultiHeadLatentAttention {
    pub fn new(
        d_model: usize,
        n_heads: usize,
        head_dim: usize,
        kv_latent_dim: usize,
        rope_dim: usize,
        seed: u64,
    ) -> Self {
        let mut rng = SplitMix64::new(seed);
        let proj = n_heads * head_dim;
        let init = |n: usize, r: &mut SplitMix64, s: f32| -> Vec<f32> {
            (0..n).map(|_| r.next_signed(s)).collect()
        };
        let s_m = (1.0 / (d_model.max(1) as f32)).sqrt();
        let s_c = (1.0 / (kv_latent_dim.max(1) as f32)).sqrt();
        let s_p = (1.0 / (proj.max(1) as f32)).sqrt();
        Self {
            d_model,
            n_heads,
            head_dim,
            kv_latent_dim,
            rope_dim,
            w_q: init(d_model * proj, &mut rng, s_m),
            w_dkv: init(d_model * kv_latent_dim, &mut rng, s_m),
            w_kr: init(d_model * rope_dim, &mut rng, s_m),
            w_uk: init(kv_latent_dim * proj, &mut rng, s_c),
            w_uv: init(kv_latent_dim * proj, &mut rng, s_c),
            w_o: init(proj * d_model, &mut rng, s_p),
        }
    }

    /// Exact KV-cache compression ratio `r_KV = (d_c + d_R) / (2 * n_h * d_h)`.
    pub fn kv_compression_ratio(&self) -> f32 {
        let mha_scalars = (2 * self.n_heads * self.head_dim).max(1) as f32;
        ((self.kv_latent_dim + self.rope_dim) as f32) / mha_scalars
    }

    fn matvec(x: &[f32], w: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; out_dim];
        for (j, slot) in out.iter_mut().enumerate() {
            let row = j * in_dim;
            let mut acc = 0.0f32;
            for (i, &xv) in x.iter().enumerate().take(in_dim) {
                acc += xv * w[row + i];
            }
            *slot = acc;
        }
        out
    }

    /// Projects token `h_t` into compressed cache entry `[c_t^{KV}; k_t^R]`.
    pub fn compress_kv(&self, h_t: &[f32]) -> MlaLatentCacheEntry {
        MlaLatentCacheEntry {
            c_kv: Self::matvec(h_t, &self.w_dkv, self.d_model, self.kv_latent_dim),
            k_r: Self::matvec(h_t, &self.w_kr, self.d_model, self.rope_dim),
        }
    }

    /// Runs causal MLA attention over sequence `seq`, returning `(outputs, compressed_cache)`.
    pub fn forward_causal(&self, seq: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<MlaLatentCacheEntry>) {
        let proj = self.n_heads * self.head_dim;
        let cache: Vec<MlaLatentCacheEntry> = seq.iter().map(|h| self.compress_kv(h)).collect();
        let keys: Vec<Vec<f32>> = cache
            .iter()
            .map(|c| Self::matvec(&c.c_kv, &self.w_uk, self.kv_latent_dim, proj))
            .collect();
        let vals: Vec<Vec<f32>> = cache
            .iter()
            .map(|c| Self::matvec(&c.c_kv, &self.w_uv, self.kv_latent_dim, proj))
            .collect();
        let scale = 1.0 / ((self.head_dim.max(1) as f32).sqrt());

        let mut outputs = Vec::with_capacity(seq.len());
        for (t, h_t) in seq.iter().enumerate() {
            let q = Self::matvec(h_t, &self.w_q, self.d_model, proj);
            let mut ctx = vec![0.0f32; proj];
            for head in 0..self.n_heads {
                let off = head * self.head_dim;
                let q_h = &q[off..off + self.head_dim];
                let mut scores = Vec::with_capacity(t + 1);
                for key_j in keys.iter().take(t + 1) {
                    let k_h = &key_j[off..off + self.head_dim];
                    let dot: f32 = q_h.iter().zip(k_h.iter()).map(|(a, b)| a * b).sum();
                    scores.push(dot * scale);
                }
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let sum_e: f32 = exps.iter().sum::<f32>().max(1e-12);
                for e in &mut exps {
                    *e /= sum_e;
                }
                for (j, &w_j) in exps.iter().enumerate() {
                    let v_h = &vals[j][off..off + self.head_dim];
                    for d in 0..self.head_dim {
                        ctx[off + d] += w_j * v_h[d];
                    }
                }
            }
            outputs.push(Self::matvec(&ctx, &self.w_o, proj, self.d_model));
        }
        (outputs, cache)
    }
}

/// DeepSeek-V3 style Auxiliary-Loss-Free Sparse MoE Router.
///
/// Routing law:
/// - Expert selection uses biased scores: `S = TopK_i(s_i + b_i)`.
/// - Gating weights use **unmodified** affinities: `g_i = s_i / sum_{j in S} s_j` for `i in S`.
/// - Bias update reduces load imbalance without adding task-degrading auxiliary loss terms.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct AuxLossFreeMoeRouter {
    pub num_experts: usize,
    pub top_k: usize,
    pub bias: Vec<f32>,
    pub bias_step: f32,
}

#[allow(dead_code)]
impl AuxLossFreeMoeRouter {
    pub fn new(num_experts: usize, top_k: usize, bias_step: f32) -> Self {
        Self {
            num_experts: num_experts.max(1),
            top_k: top_k.clamp(1, num_experts.max(1)),
            bias: vec![0.0f32; num_experts.max(1)],
            bias_step,
        }
    }

    /// Routes one token returning `(expert_idx, gating_weight)` pairs on the simplex (`sum = 1`).
    pub fn route(&self, raw_affinities: &[f32]) -> Vec<(usize, f32)> {
        // Sigmoid-bounded positive affinities s_i in (0, 1).
        let s: Vec<f32> = raw_affinities
            .iter()
            .take(self.num_experts)
            .map(|&x| 1.0 / (1.0 + (-x).exp()))
            .collect();
        let mut ranked: Vec<(usize, f32)> = s
            .iter()
            .enumerate()
            .map(|(i, &si)| (i, si + self.bias[i]))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let chosen: Vec<usize> = ranked
            .into_iter()
            .take(self.top_k)
            .map(|(i, _)| i)
            .collect();
        let denom: f32 = chosen.iter().map(|&i| s[i]).sum::<f32>().max(1e-12);
        chosen.into_iter().map(|i| (i, s[i] / denom)).collect()
    }

    /// Updates dynamic balancing bias `b_i` from observed load counts vs uniform target.
    pub fn update_balance_bias(&mut self, observed_loads: &[f32]) {
        if observed_loads.is_empty() {
            return;
        }
        let target = observed_loads.iter().sum::<f32>() / (self.num_experts as f32);
        for (b, &load) in self.bias.iter_mut().zip(observed_loads.iter()) {
            let err = target - load;
            *b += self.bias_step * err.signum();
        }
    }
}

/// Unified Dual-Head MOIRA v2 output combining autoregressive text logits
/// and tropical Min-Max-Plus (`PNNv2`) decision policy scores from the same latent state.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct MoiraV2DualOutput {
    pub text_logits: Vec<f32>,
    pub decision_scores: Vec<f32>,
    pub kv_compression_ratio: f32,
}

/// Minimal executable reference wiring MLA + Aux-Loss-Free MoE + Dual Head (Text + Decision).
#[allow(dead_code)]
pub struct MoiraV2DualHead {
    pub mla: MultiHeadLatentAttention,
    pub router: AuxLossFreeMoeRouter,
    pub policy_head: MinMaxPlusDense,
    w_lm: Vec<f32>,
    vocab_size: usize,
}

#[allow(dead_code)]
impl MoiraV2DualHead {
    pub fn new(d_model: usize, vocab_size: usize, n_decisions: usize, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let scale = (1.0 / (d_model.max(1) as f32)).sqrt();
        let w_lm = (0..d_model * vocab_size)
            .map(|_| rng.next_signed(scale))
            .collect();
        Self {
            mla: MultiHeadLatentAttention::new(
                d_model,
                4,
                (d_model / 4).max(2),
                d_model / 4,
                4,
                seed,
            ),
            router: AuxLossFreeMoeRouter::new(8, 2, 0.01),
            policy_head: MinMaxPlusDense::new(d_model, n_decisions, &mut rng, scale),
            w_lm,
            vocab_size,
        }
    }

    pub fn forward(&self, hidden_seq: &[Vec<f32>]) -> MoiraV2DualOutput {
        let (attn_out, _cache) = self.mla.forward_causal(hidden_seq);
        let last = attn_out
            .last()
            .expect("hidden_seq must be non-empty for dual head");
        let text_logits =
            MultiHeadLatentAttention::matvec(last, &self.w_lm, self.mla.d_model, self.vocab_size);
        let decision_scores = self.policy_head.forward_exact(last);
        MoiraV2DualOutput {
            text_logits,
            decision_scores,
            kv_compression_ratio: self.mla.kv_compression_ratio(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AuxLossFreeMoeRouter, MoiraV2DualHead, MultiHeadLatentAttention};

    #[test]
    fn test_mla_kv_compression_ratio_and_causal_invariance() {
        // Standard MHA: 2 * 4 * 8 = 64 scalars/token; MLA: d_c=8 + d_R=4 = 12 scalars/token.
        // Exact compression ratio = 12 / 64 = 0.1875 (< 1, ~5.3x smaller KV cache).
        let mla = MultiHeadLatentAttention::new(32, 4, 8, 8, 4, 369);
        let ratio = mla.kv_compression_ratio();
        assert!((ratio - 0.1875).abs() < 1e-6);
        assert!(ratio < 0.25);

        let seq_a = vec![vec![0.1f32; 32], vec![0.2f32; 32], vec![0.3f32; 32]];
        let seq_b = vec![vec![0.1f32; 32], vec![0.2f32; 32], vec![9.9f32; 32]];
        let (out_a, cache_a) = mla.forward_causal(&seq_a);
        let (out_b, _) = mla.forward_causal(&seq_b);
        assert_eq!(cache_a[0].c_kv.len(), 8);
        assert_eq!(cache_a[0].k_r.len(), 4);
        // Causal proof: changing token 2 cannot affect output at position 0 or 1.
        for pos in 0..2 {
            for d in 0..32 {
                assert!((out_a[pos][d] - out_b[pos][d]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_aux_loss_free_moe_simplex_and_bias_balancing() {
        let mut router = AuxLossFreeMoeRouter::new(4, 2, 0.05);
        let affinities = [2.0f32, 1.5, 0.1, -0.5];
        let routed = router.route(&affinities);
        assert_eq!(routed.len(), 2);
        let sum_g: f32 = routed.iter().map(|(_, g)| *g).sum();
        assert!(
            (sum_g - 1.0).abs() < 1e-6,
            "gating weights must sum to 1 on simplex"
        );
        assert!(routed.iter().all(|(_, g)| *g > 0.0));

        // Overloaded expert 0 must get negative bias adjustment; underloaded expert 3 positive.
        router.update_balance_bias(&[10.0, 2.0, 0.0, 0.0]);
        assert!(router.bias[0] < 0.0);
        assert!(router.bias[3] > 0.0);
    }

    #[test]
    fn test_moira_v2_unified_dual_head_text_and_decision() {
        let model = MoiraV2DualHead::new(32, 64, 3, 369);
        let seq = vec![vec![0.25f32; 32], vec![-0.1f32; 32]];
        let out = model.forward(&seq);
        assert_eq!(out.text_logits.len(), 64);
        assert_eq!(out.decision_scores.len(), 3);
        assert!(out.kv_compression_ratio < 0.5);
        assert!(out.text_logits.iter().all(|v| v.is_finite()));
        assert!(out.decision_scores.iter().all(|v| v.is_finite()));
    }
}
