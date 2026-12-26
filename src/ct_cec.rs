// Copyright (C) 2026 ANISAYAK MITRA
// SPDX-License-Identifier: GPL-3.0-or-later
//
// MOIRA — Cayley-Tropical Contractive Equilibrium Core (CT-CEC)
//
// A standalone, post-Transformer sequence & reasoning core (ZERO O(L^2) dot-product self-attention):
//   1. Exact Orthogonal State Evolution on SO(d) via Block-2x2 Rational Givens-Cayley Rotations:
//        Q_i(theta) = [[(1 - t^2)/(1 + t^2), -2t/(1 + t^2)],
//                      [2t/(1 + t^2),        (1 - t^2)/(1 + t^2)]]
//      Proof: Q^T Q = I, det(Q) = +1, ||Q(theta) h||_2 == ||h||_2 identically in O(d) time.
//   2. Lyapunov-Stable O(L * d) Linear-Time Memory Recurrence:
//        s_t = lambda * Q(theta_t) * s_{t-1} + (1 - lambda) * u_t,  lambda in (0, 1).
//      Proof: spectral radius rho(lambda * Q) = lambda < 1 => ||s_t||_2 <= max(||s_0||_2, sup ||u||_2).
//   3. Multiplier-Free Tropical (max, +) Difference-of-Convex (DC) Feature Mixer:
//        m_i(x) = max_j (x_j + W_ij) - max_k (x_k + V_ik)
//      Proof: Strictly 2-Lipschitz in l_infinity with zero floating-point multiplications.
//   4. Effort-Adaptive Banach Fixed-Point Equilibrium Solver (`EffortLevel::Low..Max`):
//        T(h; x) = (1 - gamma) * x + gamma * Q(phi) * tanh(h),  gamma in (0, 1).
//      Proof: Since ||Q||_2 = 1 and tanh is 1-Lipschitz, ||T(u) - T(v)||_2 <= gamma ||u - v||_2.
//      By the Banach Fixed-Point Theorem, a unique equilibrium h* = T(h*; x) exists and
//      iterating h_{k+1} = T(h_k; x) satisfies ||h_k - h*||_2 <= (gamma^k / (1 - gamma)) ||h_1 - h_0||_2.

#![forbid(unsafe_code)]

use crate::pnn::SplitMix64;
use serde::{Deserialize, Serialize};

/// Effort level controlling MOIRA's equilibrium precision, reasoning steps, and agentic budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EffortLevel {
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl EffortLevel {
    pub fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "low" => Self::Low,
            "medium" | "med" => Self::Medium,
            "high" => Self::High,
            "xhigh" | "extra" => Self::XHigh,
            "max" => Self::Max,
            _ => Self::Medium,
        }
    }

    /// Maximum fixed-point solver iterations allowed for this effort tier.
    pub fn max_equilibrium_steps(self) -> usize {
        match self {
            Self::Low => 2,
            Self::Medium => 4,
            Self::High => 8,
            Self::XHigh => 16,
            Self::Max => 32,
        }
    }

    /// Target residual tolerance `||h_{k+1} - h_k||_2` for early convergence exit.
    pub fn residual_tolerance(self) -> f32 {
        match self {
            Self::Low => 5e-2,
            Self::Medium => 1e-2,
            Self::High => 1e-3,
            Self::XHigh => 1e-4,
            Self::Max => 1e-5,
        }
    }

    /// Maximum autonomous agentic replanning/tool steps for this effort tier.
    pub fn max_agent_steps(self) -> usize {
        match self {
            Self::Low => 4,
            Self::Medium => 8,
            Self::High => 16,
            Self::XHigh => 32,
            Self::Max => 64,
        }
    }
}

/// Applies an exact `SO(d)` block-2x2 rational Givens-Cayley rotation in `O(d)` time.
///
/// Exact norm preservation: `||apply_givens_cayley(x, thetas)||_2 == ||x||_2`.
pub fn apply_givens_cayley(x: &[f32], thetas: &[f32]) -> Vec<f32> {
    let mut out = x.to_vec();
    let pairs = (x.len() / 2).min(thetas.len());
    for i in 0..pairs {
        let t = thetas[i];
        let denom = 1.0 + t * t;
        let c = (1.0 - t * t) / denom;
        let s = (2.0 * t) / denom;
        let x0 = x[2 * i];
        let x1 = x[2 * i + 1];
        out[2 * i] = c * x0 - s * x1;
        out[2 * i + 1] = s * x0 + c * x1;
    }
    out
}

/// Multiplier-free Tropical `(max, +)` Difference-of-Convex (DC) mixer.
///
/// Strictly 2-Lipschitz in `l_infinity`: `||m(x) - m(y)||_inf <= 2 * ||x - y||_inf`.
#[derive(Clone, Debug)]
pub struct TropicalDcMixer {
    pub dim: usize,
    pub w_pos: Vec<f32>, // [dim, dim]
    pub w_neg: Vec<f32>, // [dim, dim]
}

impl TropicalDcMixer {
    pub fn new(dim: usize, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed ^ 0x5452_4F50);
        let w_pos = (0..dim * dim).map(|_| rng.next_signed(0.25)).collect();
        let w_neg = (0..dim * dim).map(|_| rng.next_signed(0.25)).collect();
        Self { dim, w_pos, w_neg }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.dim];
        for (i, slot) in out.iter_mut().enumerate() {
            let row = i * self.dim;
            let mut max_pos = f32::NEG_INFINITY;
            let mut max_neg = f32::NEG_INFINITY;
            for (j, &xj) in x.iter().enumerate().take(self.dim) {
                let p = xj + self.w_pos[row + j];
                if p > max_pos {
                    max_pos = p;
                }
                let n = xj + self.w_neg[row + j];
                if n > max_neg {
                    max_neg = n;
                }
            }
            *slot = max_pos - max_neg;
        }
        out
    }
}

/// Output telemetry of one CT-CEC sequence + equilibrium forward pass.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EquilibriumTrace {
    pub effort: EffortLevel,
    pub steps_taken: usize,
    pub final_residual: f32,
    pub banach_error_upper_bound: f32,
    pub state_l2_norm: f32,
    pub converged: bool,
}

/// MOIRA's Post-Transformer Cayley-Tropical Contractive Equilibrium Core (CT-CEC).
#[derive(Clone, Debug)]
pub struct CayleyTropicalEquilibriumCore {
    pub dim: usize,
    /// Lyapunov state retention `lambda in (0, 1)`.
    pub lambda: f32,
    /// Banach contraction modulus `gamma in (0, 1)`.
    pub gamma: f32,
    pub seq_thetas: Vec<f32>,
    pub eq_thetas: Vec<f32>,
    pub tropical_mixer: TropicalDcMixer,
}

impl CayleyTropicalEquilibriumCore {
    pub fn new(dim: usize, lambda: f32, gamma: f32, seed: u64) -> Self {
        assert!(
            dim >= 2 && dim.is_multiple_of(2),
            "dim must be even and >= 2"
        );
        let lambda = lambda.clamp(0.05, 0.99);
        let gamma = gamma.clamp(0.05, 0.95);
        let mut rng = SplitMix64::new(seed ^ 0x4354_4345);
        let pairs = dim / 2;
        let seq_thetas = (0..pairs).map(|_| rng.next_signed(1.0)).collect();
        let eq_thetas = (0..pairs).map(|_| rng.next_signed(1.0)).collect();
        let tropical_mixer = TropicalDcMixer::new(dim, seed.wrapping_add(17));
        Self {
            dim,
            lambda,
            gamma,
            seq_thetas,
            eq_thetas,
            tropical_mixer,
        }
    }

    /// Linear-time `O(L * d)` Lyapunov-stable sequence fold using exact `SO(d)` Cayley rotations.
    pub fn fold_sequence(&self, inputs: &[Vec<f32>]) -> Vec<f32> {
        let mut state = vec![0.0f32; self.dim];
        for (t, u) in inputs.iter().enumerate() {
            // Input-conditioned phase modulation keeps rotations non-commutative in O(d).
            let step_thetas: Vec<f32> = self
                .seq_thetas
                .iter()
                .enumerate()
                .map(|(i, &th)| th + 0.1 * ((t + 1) as f32 * 0.13 + u[2 * i]).sin())
                .collect();
            let rotated = apply_givens_cayley(&state, &step_thetas);
            for i in 0..self.dim {
                state[i] = self.lambda * rotated[i] + (1.0 - self.lambda) * u[i];
            }
        }
        state
    }

    /// Strictly contractive Banach operator `T(h; x) = (1 - gamma) * x + gamma * Q(eq_thetas) * tanh(h)`.
    pub fn contractive_step(&self, h: &[f32], x: &[f32]) -> Vec<f32> {
        let th: Vec<f32> = h.iter().map(|&v| v.tanh()).collect();
        let rot = apply_givens_cayley(&th, &self.eq_thetas);
        (0..self.dim)
            .map(|i| (1.0 - self.gamma) * x[i] + self.gamma * rot[i])
            .collect()
    }

    /// Runs the full post-Transformer CT-CEC forward pass with effort-adaptive equilibrium solving.
    pub fn forward(
        &self,
        inputs: &[Vec<f32>],
        effort: EffortLevel,
    ) -> (Vec<f32>, EquilibriumTrace) {
        let seq_state = self.fold_sequence(inputs);
        let mixed = self.tropical_mixer.forward(&seq_state);
        // Anchored equilibrium input combines linear-time sequence state & tropical feature mix.
        let x: Vec<f32> = (0..self.dim)
            .map(|i| 0.5 * seq_state[i] + 0.5 * mixed[i].tanh())
            .collect();

        let max_steps = effort.max_equilibrium_steps();
        let tol = effort.residual_tolerance();
        let mut h = x.clone();
        let mut steps_taken = 0usize;
        let mut final_residual = f32::INFINITY;
        let mut converged = false;

        for step in 1..=max_steps {
            let next_h = self.contractive_step(&h, &x);
            let res = l2_distance(&next_h, &h);
            h = next_h;
            steps_taken = step;
            final_residual = res;
            if res <= tol {
                converged = true;
                break;
            }
        }

        // A-posteriori Banach error bound: ||h_k - h*||_2 <= (gamma / (1 - gamma)) * ||h_k - h_{k-1}||_2
        let banach_bound = (self.gamma / (1.0 - self.gamma)) * final_residual;
        let state_l2_norm = l2_norm(&h);
        let trace = EquilibriumTrace {
            effort,
            steps_taken,
            final_residual,
            banach_error_upper_bound: banach_bound,
            state_l2_norm,
            converged,
        };
        (h, trace)
    }
}

#[inline]
pub fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|&x| x * x).sum::<f32>().sqrt()
}

#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum::<f32>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_givens_cayley_exact_so_d_norm_preservation() {
        let x = vec![1.25, -0.75, 0.5, 2.0, -1.5, 0.3, 0.8, -0.9];
        let thetas = vec![0.42, -1.73, 3.14, 0.0];
        let y = apply_givens_cayley(&x, &thetas);
        let diff = (l2_norm(&x) - l2_norm(&y)).abs();
        assert!(
            diff < 1e-5,
            "SO(d) Cayley rotation must preserve L2 norm, diff={diff}"
        );
    }

    #[test]
    fn test_lyapunov_bounded_input_bounded_state_over_long_sequence() {
        let core = CayleyTropicalEquilibriumCore::new(16, 0.9, 0.6, 42);
        // 500-token sequence with unit-bounded inputs
        let inputs: Vec<Vec<f32>> = (0..500)
            .map(|t| {
                let mut v = vec![0.0; 16];
                v[t % 16] = if t % 2 == 0 { 1.0 } else { -1.0 };
                v
            })
            .collect();
        let state = core.fold_sequence(&inputs);
        let norm = l2_norm(&state);
        assert!(
            norm <= 1.0001,
            "Lyapunov stability requires ||s_t||_2 <= sup ||u_t||_2 = 1.0, got {norm}"
        );
    }

    #[test]
    fn test_tropical_dc_mixer_is_strictly_2_lipschitz_in_l_inf() {
        let mixer = TropicalDcMixer::new(12, 99);
        let x = vec![
            0.3, -0.7, 1.1, 0.2, -0.4, 0.9, 0.1, -0.2, 0.5, 0.8, -1.0, 0.4,
        ];
        let y = vec![
            0.5, -0.4, 0.9, 0.3, -0.2, 0.7, 0.2, -0.5, 0.6, 0.7, -0.8, 0.1,
        ];
        let mx = mixer.forward(&x);
        let my = mixer.forward(&y);
        let dx_inf = x
            .iter()
            .zip(y.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dm_inf = mx
            .iter()
            .zip(my.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            dm_inf <= 2.0 * dx_inf + 1e-5,
            "Tropical DC mixer must be 2-Lipschitz in l_inf: {dm_inf} > 2 * {dx_inf}"
        );
    }

    #[test]
    fn test_banach_contraction_and_effort_level_monotonic_precision() {
        let core = CayleyTropicalEquilibriumCore::new(16, 0.85, 0.65, 369);
        let x = vec![0.5; 16];
        let u = vec![1.0; 16];
        let v = vec![-1.0; 16];
        let tu = core.contractive_step(&u, &x);
        let tv = core.contractive_step(&v, &x);
        assert!(
            l2_distance(&tu, &tv) <= core.gamma * l2_distance(&u, &v) + 1e-5,
            "Operator T must be a strict gamma-contraction"
        );

        let inputs = vec![vec![0.4; 16], vec![-0.2; 16], vec![0.7; 16]];
        let (_, low_trace) = core.forward(&inputs, EffortLevel::Low);
        let (_, max_trace) = core.forward(&inputs, EffortLevel::Max);
        assert!(
            max_trace.final_residual <= low_trace.final_residual,
            "Higher effort must achieve tighter equilibrium residual"
        );
        assert!(
            max_trace.converged,
            "Max effort should converge to tolerance"
        );
    }
}
