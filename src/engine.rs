// Copyright (C) 2026 ANISAYAK MITRA
// SPDX-License-Identifier: GPL-3.0-or-later
//
// FATE-O-SISTERS (MOIRA) — 100% Rust Latent Reasoning Engine (v2)
// Implements:
//   1. Sinusoidal positional encoding (breaks permutation symmetry of bag-of-words mean pooling)
//   2. Huginn-style recurrent depth: input re-injection s_i = R(e, s_{i-1}) + sandwich RMSNorm
//   3. Logit-space Shannon entropy + KL-divergence early exit D_KL(P_k || P_{k-1}) >= 0 (Gibbs' ineq.)
//   4. Convex simplex 3:6:9 mixing law: pi = softmax([ln 3, ln 6, ln 9]) = (1/6, 1/3, 1/2) in Delta^2
//   5. Real top-K salient coordinate cache (replacing dummy 0..16 indices).

use crate::pnn::SplitMix64;

/// Compact 2D tensor (`[rows, cols]`) backed by contiguous `Vec<f32>`.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct Tensor2D {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

#[allow(dead_code)]
impl Tensor2D {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0f32; rows * cols],
        }
    }

    pub fn dims(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }

    pub fn to_vec1(&self) -> Vec<f32> {
        self.data.clone()
    }
}

/// On-device latent reasoning engine implementing the MOIRA v2 3-6-9
/// Clotho / Lachesis / Atropos perspective architecture in pure Rust.
pub struct MoiraEngine {
    vocab_size: usize,
    hidden_dim: usize,
    /// Top-K salient hidden coordinate indices captured during the Lachesis loop.
    index_cache: Option<Vec<u32>>,
    /// Unnormalized log-weights on the 2-simplex Delta^2, initialized to [ln 3, ln 6, ln 9].
    pub mix_logits: [f32; 3],
    /// Adaptive early-exit KL threshold (Huginn-3.5B style: 5e-4 default).
    pub kl_exit_threshold: f32,
    w_embed: Vec<f32>,
    w_clotho: Vec<f32>,
    w_lachesis: Vec<f32>,
    w_lachesis_inj: Vec<f32>,
    w_atropos: Vec<f32>,
    w_out: Vec<f32>,
}

impl MoiraEngine {
    pub const MAX_LOOM_STEPS: usize = 9;
    pub const MIN_LOOM_STEPS: usize = 2;
    pub const DEFAULT_KL_EXIT_THRESHOLD: f32 = 5e-4;
    pub const RMS_EPS: f32 = 1e-5;

    pub fn new(vocab_size: usize, hidden_dim: usize) -> Result<Self, String> {
        let v = vocab_size.max(1);
        let h = hidden_dim.max(1);
        let scale = (1.0f32 / (h as f32)).sqrt();
        let mut rng = SplitMix64::new(369_2026);

        let mut init_vec = |n: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(rng.next_signed(scale));
            }
            out
        };

        Ok(Self {
            vocab_size: v,
            hidden_dim: h,
            index_cache: None,
            mix_logits: [3.0f32.ln(), 6.0f32.ln(), 9.0f32.ln()],
            kl_exit_threshold: Self::DEFAULT_KL_EXIT_THRESHOLD,
            w_embed: init_vec(v * h),
            w_clotho: init_vec(h * h),
            w_lachesis: init_vec(h * h),
            w_lachesis_inj: init_vec(h * h),
            w_atropos: init_vec(h * h),
            w_out: init_vec(h * v),
        })
    }

    /// Simplex mixing weights `pi = softmax(mix_logits)` in `Delta^2`.
    /// By construction: `pi_i > 0` and `sum(pi_i) = 1`.
    pub fn mixing_weights(&self) -> [f32; 3] {
        let max_l = self
            .mix_logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let e0 = (self.mix_logits[0] - max_l).exp();
        let e1 = (self.mix_logits[1] - max_l).exp();
        let e2 = (self.mix_logits[2] - max_l).exp();
        let sum = (e0 + e1 + e2).max(1e-12);
        [e0 / sum, e1 / sum, e2 / sum]
    }

    /// Returns the most recently cached top-K salient coordinate indices.
    #[allow(dead_code)]
    pub fn cached_indices(&self) -> Option<&[u32]> {
        self.index_cache.as_deref()
    }

    fn rms_norm(x: &[f32]) -> Vec<f32> {
        let n = x.len().max(1) as f32;
        let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / n;
        let inv = 1.0 / (mean_sq + Self::RMS_EPS).sqrt();
        x.iter().map(|&v| v * inv).collect()
    }

    fn matvec(vec_in: &[f32], mat: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; out_dim];
        for j in 0..out_dim {
            let mut acc = 0.0f32;
            for i in 0..in_dim {
                acc += vec_in[i] * mat[i * out_dim + j];
            }
            out[j] = acc;
        }
        out
    }

    fn matvec_tanh(vec_in: &[f32], mat: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
        let mut out = Self::matvec(vec_in, mat, in_dim, out_dim);
        for v in &mut out {
            *v = v.tanh();
        }
        out
    }

    /// Sinusoidal positional encoding breaking bag-of-words permutation symmetry.
    fn encode_sequence_with_position(&self, tokens: &[u32]) -> Vec<f32> {
        let h = self.hidden_dim;
        let mut h_input = vec![0.0f32; h];
        let inv_len = 1.0 / (tokens.len() as f32);
        for (pos, &tok) in tokens.iter().enumerate() {
            let idx = (tok as usize) % self.vocab_size;
            let row = idx * h;
            let p = pos as f32;
            for d in 0..h {
                let freq = 10000.0f32.powf(-(d as f32) / (h.max(1) as f32));
                let pe = if d % 2 == 0 {
                    (p * freq).sin()
                } else {
                    (p * freq).cos()
                };
                // Multiplicative phase modulation strictly breaks additive permutation symmetry:
                // sum_p e[x_p] * (1 + 0.5 * PE(p)) != sum_p e[x_{pi(p)}] * (1 + 0.5 * PE(p)).
                h_input[d] += self.w_embed[row + d] * (1.0 + 0.5 * pe) * inv_len;
            }
        }
        Self::rms_norm(&h_input)
    }

    fn softmax(logits: &[f32]) -> Vec<f32> {
        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps: Vec<f32> = logits.iter().map(|&x| (x - max_v).exp()).collect();
        let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
        for v in &mut exps {
            *v /= sum;
        }
        exps
    }

    /// Computes normalized Shannon entropy in `[0, 1]` over a probability distribution.
    pub fn normalized_entropy(probs: &[f32]) -> f32 {
        if probs.len() <= 1 {
            return 0.0;
        }
        let max_entropy = (probs.len() as f32).ln();
        let mut h = 0.0f32;
        for &p in probs {
            if p > 1e-9 {
                h -= p * p.ln();
            }
        }
        (h / max_entropy).clamp(0.0, 1.0)
    }

    /// Computes Kullback-Leibler divergence `D_KL(p || q) = sum p_i ln(p_i / q_i)`.
    /// By Gibbs' inequality: `D_KL(p || q) >= 0` with equality iff `p = q`.
    pub fn kl_divergence(p: &[f32], q: &[f32]) -> f32 {
        let mut kl = 0.0f32;
        for (&pi, &qi) in p.iter().zip(q.iter()) {
            let pi_c = pi.max(1e-12);
            let qi_c = qi.max(1e-12);
            if pi > 0.0 {
                kl += pi * (pi_c / qi_c).ln();
            }
        }
        kl.max(0.0)
    }

    /// Top-K salient coordinate cache selecting the `k` dimensions with largest `|s[d]|`.
    fn top_k_indices(state: &[f32], k: usize) -> Vec<u32> {
        let mut pairs: Vec<(usize, f32)> = state
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v.abs()))
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        pairs
            .into_iter()
            .take(k.min(state.len()))
            .map(|(i, _)| i as u32)
            .collect()
    }

    /// Executes the MOIRA v2 3-6-9 forward pass over `tokens` with:
    /// - positional phase encoding
    /// - Huginn-style input re-injection & sandwich RMSNorm
    /// - logit-space KL early exit & logit-space Shannon entropy DSR gate
    /// Returns `(logits, agent_gate_triggered, logit_normalized_entropy)`.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<(Tensor2D, bool, f32), String> {
        let (logits, gate, entropy, _steps, _last_kl) = self.forward_with_diagnostics(tokens)?;
        Ok((logits, gate, entropy))
    }

    /// Detailed forward pass returning `(logits, gate_triggered, entropy, steps_executed, last_kl)`.
    pub fn forward_with_diagnostics(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Tensor2D, bool, f32, usize, f32), String> {
        if tokens.is_empty() {
            return Ok((Tensor2D::zeros(1, self.vocab_size), false, 0.0, 0, 0.0));
        }

        let h = self.hidden_dim;
        let e = self.encode_sequence_with_position(tokens);

        // --- PHASE 3: CLOTHO (Velocity / Positional Context Head) ---
        let v_velocity = Self::rms_norm(&Self::matvec_tanh(&e, &self.w_clotho, h, h));

        // --- PHASE 6: LACHESIS (Huginn-Style Weight-Shared Recurrent Depth with Input Re-Injection) ---
        let mut v_stability = e.clone();
        let mut prev_probs: Option<Vec<f32>> = None;
        let mut steps_executed = 0usize;
        let mut last_kl = f32::INFINITY;
        let alpha = 0.5f32; // Damped convex contraction factor in (0, 1)

        for k in 0..Self::MAX_LOOM_STEPS {
            steps_executed = k + 1;
            let state_part = Self::matvec(&v_stability, &self.w_lachesis, h, h);
            let inj_part = Self::matvec(&e, &self.w_lachesis_inj, h, h);
            let mut candidate = vec![0.0f32; h];
            for d in 0..h {
                candidate[d] = (state_part[d] + inj_part[d]).tanh();
            }
            // Sandwich RMSNorm damped residual update: convex combination keeps state norm bounded.
            let normed_prev = Self::rms_norm(&v_stability);
            let normed_cand = Self::rms_norm(&candidate);
            for d in 0..h {
                v_stability[d] = (1.0 - alpha) * normed_prev[d] + alpha * normed_cand[d];
            }

            if k == 0 {
                self.index_cache = Some(Self::top_k_indices(&v_stability, 16));
            }

            // Logit-space KL early exit check (Huginn-3.5B criterion).
            let step_logits = Self::matvec(&v_stability, &self.w_out, h, self.vocab_size);
            let step_probs = Self::softmax(&step_logits);
            if let Some(ref prev) = prev_probs {
                last_kl = Self::kl_divergence(&step_probs, prev);
                if steps_executed >= Self::MIN_LOOM_STEPS && last_kl < self.kl_exit_threshold {
                    break;
                }
            }
            prev_probs = Some(step_probs);
        }

        // --- PHASE 9: ATROPOS (Integrity Validator & Causal Gate) ---
        let v_integrity = Self::rms_norm(&Self::matvec_tanh(&v_stability, &self.w_atropos, h, h));

        // Convex simplex 3:6:9 Mixing Law: V_mixed = sum_i pi_i V_i, pi in Delta^2
        let [w3, w6, w9] = self.mixing_weights();
        let mut v_mixed = vec![0.0f32; h];
        for d in 0..h {
            v_mixed[d] = w3 * v_velocity[d] + w6 * v_stability[d] + w9 * v_integrity[d];
        }

        let logits = Self::matvec(&v_mixed, &self.w_out, h, self.vocab_size);
        // Correct DSR entropy domain: compute over vocabulary logits, NOT tanh-bounded hidden states.
        let vocab_probs = Self::softmax(&logits);
        let logit_entropy = Self::normalized_entropy(&vocab_probs);
        let agent_gate_triggered = logit_entropy > 0.666;

        Ok((
            Tensor2D {
                rows: 1,
                cols: self.vocab_size,
                data: logits,
            },
            agent_gate_triggered,
            logit_entropy,
            steps_executed,
            if last_kl.is_finite() { last_kl } else { 0.0 },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::MoiraEngine;

    #[test]
    fn test_moira_engine_forward_produces_valid_logits() {
        let mut engine = MoiraEngine::new(256, 32).expect("engine initializes");
        let (logits, _gate, entropy) = engine.forward(&[10, 42, 99, 128]).expect("forward passes");
        assert_eq!(logits.dims(), [1, 256]);
        assert!((0.0..=1.0).contains(&entropy));
        assert!(engine.cached_indices().is_some_and(|c| c.len() == 16));
    }

    #[test]
    fn test_moira_engine_empty_tokens_safe() {
        let mut engine = MoiraEngine::new(128, 16).expect("engine initializes");
        let (logits, gate, entropy) = engine.forward(&[]).expect("empty forward passes");
        assert_eq!(logits.dims(), [1, 128]);
        assert!(!gate);
        assert_eq!(entropy, 0.0);
    }

    #[test]
    fn test_simplex_mixing_law_and_positional_symmetry_breaking() {
        let mut engine = MoiraEngine::new(128, 32).expect("engine initializes");
        let [w3, w6, w9] = engine.mixing_weights();
        assert!((w3 - 3.0 / 18.0).abs() < 1e-6);
        assert!((w6 - 6.0 / 18.0).abs() < 1e-6);
        assert!((w9 - 9.0 / 18.0).abs() < 1e-6);
        assert!((w3 + w6 + w9 - 1.0).abs() < 1e-6);

        // Permutation symmetry broken: [1, 2, 3] != [3, 2, 1]
        let (a, _, _) = engine.forward(&[1, 2, 3]).expect("forward a");
        let (b, _, _) = engine.forward(&[3, 2, 1]).expect("forward b");
        let diff: f32 = a
            .data
            .iter()
            .zip(b.data.iter())
            .map(|(x, y)| (x - y).abs())
            .sum();
        assert!(diff > 1e-4, "positional encoding must distinguish order");
    }

    #[test]
    fn test_gibbs_inequality_for_kl_early_exit() {
        let p = [0.7f32, 0.2, 0.1];
        let q = [0.4f32, 0.4, 0.2];
        assert!(MoiraEngine::kl_divergence(&p, &p) < 1e-6);
        assert!(MoiraEngine::kl_divergence(&p, &q) > 0.0);
        assert!(MoiraEngine::kl_divergence(&q, &p) > 0.0);
    }
}
