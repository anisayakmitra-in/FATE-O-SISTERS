// Copyright (C) 2026 ANISAYAK MITRA
// SPDX-License-Identifier: GPL-3.0-or-later
//
// MOIRA v2 — Low-Parameter Native Multimodal Encoder (GPT-6.3 Astra style),
// Adaptive Always-On Thinking Controller (Claude Mythos 5.2 style), and
// High-Res Moment Re-Inspection / Parallel Fan-Out Planner (GPT-Ada / Voyager style).
//
// Strictly pure Rust, zero extra dependencies, `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use crate::pnn::SplitMix64;

/// Supported native input modalities projected into MOIRA's shared `d_model` latent space.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Modality {
    ImagePatch2D,
    VideoTubelet3D,
    AudioSpectrogram2D,
}

/// Adaptive FPS frame-selection summary proving token reduction on static video segments.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct AdaptiveVideoResult {
    pub total_frames: usize,
    pub selected_frame_indices: Vec<usize>,
    pub joint_tokens: Vec<Vec<f32>>,
    pub token_compression_ratio: f32,
}

/// Native low-parameter multimodal patch/tubelet encoder mapping images, joint video frames
/// (with motion-adaptive FPS sampling, inspired by GPT-6.3 Astra `video_read`), and audio
/// spectrograms onto MOIRA's RMS-normalized `d_model` hypersphere.
///
/// Norm-preservation proof:
/// Every output token passes through `RMSNorm`, so `||z||_2 = sqrt(d_model)` (up to `eps`),
/// preventing high-energy image/video/audio inputs from dominating text tokens in MLA attention.
#[allow(dead_code)]
pub struct UnifiedMultimodalEncoder {
    pub d_model: usize,
    pub patch_dim: usize,
    w_image: Vec<f32>,
    w_video: Vec<f32>,
    w_audio: Vec<f32>,
    pub motion_threshold: f32,
}

#[allow(dead_code)]
impl UnifiedMultimodalEncoder {
    pub const RMS_EPS: f32 = 1e-5;

    pub fn new(d_model: usize, patch_dim: usize, motion_threshold: f32, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let scale = (1.0 / (patch_dim.max(1) as f32)).sqrt();
        let n = d_model.max(1) * patch_dim.max(1);
        let mut init = || -> Vec<f32> { (0..n).map(|_| rng.next_signed(scale)).collect() };
        Self {
            d_model: d_model.max(1),
            patch_dim: patch_dim.max(1),
            w_image: init(),
            w_video: init(),
            w_audio: init(),
            motion_threshold: motion_threshold.max(0.0),
        }
    }

    fn rms_norm(v: &[f32]) -> Vec<f32> {
        let n = v.len().max(1) as f32;
        let mean_sq = v.iter().map(|&x| x * x).sum::<f32>() / n;
        let inv = 1.0 / (mean_sq + Self::RMS_EPS).sqrt();
        v.iter().map(|&x| x * inv).collect()
    }

    fn project(&self, modality: Modality, patch: &[f32]) -> Vec<f32> {
        let w = match modality {
            Modality::ImagePatch2D => &self.w_image,
            Modality::VideoTubelet3D => &self.w_video,
            Modality::AudioSpectrogram2D => &self.w_audio,
        };
        let mut out = vec![0.0f32; self.d_model];
        for (j, slot) in out.iter_mut().enumerate() {
            let row = j * self.patch_dim;
            let mut acc = 0.0f32;
            for (i, &xv) in patch.iter().enumerate().take(self.patch_dim) {
                acc += xv * w[row + i];
            }
            *slot = acc;
        }
        Self::rms_norm(&out)
    }

    /// Encodes a single 2D image patch onto the `sqrt(d_model)` RMS sphere.
    pub fn encode_image_patch(&self, patch: &[f32]) -> Vec<f32> {
        self.project(Modality::ImagePatch2D, patch)
    }

    /// Encodes a native audio spectrogram patch (no intermediate speech-to-text transcription).
    pub fn encode_audio_patch(&self, spectrogram_patch: &[f32]) -> Vec<f32> {
        self.project(Modality::AudioSpectrogram2D, spectrogram_patch)
    }

    /// Computes relative motion delta `delta_t = ||F_t - F_{t-1}||_2 / (||F_{t-1}||_2 + eps)`.
    pub fn frame_motion_delta(prev: &[f32], curr: &[f32]) -> f32 {
        let diff_sq: f32 = prev
            .iter()
            .zip(curr.iter())
            .map(|(a, b)| {
                let d = b - a;
                d * d
            })
            .sum();
        let prev_norm = prev.iter().map(|a| a * a).sum::<f32>().sqrt();
        diff_sq.sqrt() / (prev_norm + Self::RMS_EPS)
    }

    /// Agentic adaptive-FPS video encoder (GPT-6.3 Astra style):
    /// merges static consecutive frames into joint tubelets and preserves high FPS
    /// on brief high-motion moments, strictly reducing token count `<= total_frames`.
    pub fn encode_video_adaptive(
        &self,
        frames: &[Vec<f32>],
        max_tokens: usize,
    ) -> AdaptiveVideoResult {
        if frames.is_empty() || max_tokens == 0 {
            return AdaptiveVideoResult {
                total_frames: frames.len(),
                selected_frame_indices: Vec::new(),
                joint_tokens: Vec::new(),
                token_compression_ratio: 0.0,
            };
        }

        let mut selected = vec![0usize];
        for t in 1..frames.len() {
            let delta = Self::frame_motion_delta(&frames[t - 1], &frames[t]);
            if delta >= self.motion_threshold {
                selected.push(t);
            }
        }
        // Always cap strictly at `max_tokens` by evenly subsampling if needed.
        if selected.len() > max_tokens {
            let step = (selected.len() as f32) / (max_tokens as f32);
            selected = (0..max_tokens)
                .map(|i| selected[((i as f32) * step) as usize])
                .collect();
        }

        let mut joint_tokens = Vec::with_capacity(selected.len());
        for (pos, &start_idx) in selected.iter().enumerate() {
            let end_idx = selected.get(pos + 1).copied().unwrap_or(frames.len());
            let mut merged = vec![0.0f32; self.patch_dim];
            let span = (end_idx - start_idx).max(1) as f32;
            for frame in frames.iter().take(end_idx).skip(start_idx) {
                for (d, &val) in frame.iter().enumerate().take(self.patch_dim) {
                    merged[d] += val / span;
                }
            }
            joint_tokens.push(self.project(Modality::VideoTubelet3D, &merged));
        }

        let ratio = (joint_tokens.len() as f32) / (frames.len() as f32);
        AdaptiveVideoResult {
            total_frames: frames.len(),
            selected_frame_indices: selected,
            joint_tokens,
            token_compression_ratio: ratio,
        }
    }
}

/// Adaptive thinking effort tiers inspired by Claude Mythos 5.2 & GPT-6.3 Astra.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ThinkingEffort {
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl ThinkingEffort {
    pub const fn max_steps(self) -> usize {
        match self {
            Self::Low => 2,
            Self::Medium => 4,
            Self::High => 6,
            Self::XHigh => 9,
            Self::Max => 12,
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct ThinkingDecision {
    pub effort: ThinkingEffort,
    pub allocated_steps: usize,
    pub escalate_to_orchestrator: bool,
    pub remaining_budget: usize,
}

/// Always-on adaptive thinking controller with strict finite-termination proof:
/// every decision consumes `c >= 1` units from `budget`, guaranteeing termination in
/// `<= min(effort.max_steps(), budget)` steps.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct MythosThinkingController {
    pub remaining_budget: usize,
    pub orchestrator_entropy_threshold: f32,
}

#[allow(dead_code)]
impl MythosThinkingController {
    pub fn new(total_budget: usize, orchestrator_entropy_threshold: f32) -> Self {
        Self {
            remaining_budget: total_budget,
            orchestrator_entropy_threshold,
        }
    }

    pub fn plan_step(&mut self, logit_entropy: f32, kl_delta: f32) -> ThinkingDecision {
        let effort = if logit_entropy > 0.85 || kl_delta > 0.25 {
            ThinkingEffort::Max
        } else if logit_entropy > 0.666 || kl_delta > 0.10 {
            ThinkingEffort::XHigh
        } else if logit_entropy > 0.45 {
            ThinkingEffort::High
        } else if logit_entropy > 0.25 {
            ThinkingEffort::Medium
        } else {
            ThinkingEffort::Low
        };
        let allocated_steps = effort.max_steps().min(self.remaining_budget);
        self.remaining_budget = self.remaining_budget.saturating_sub(allocated_steps);
        let escalate_to_orchestrator =
            logit_entropy > self.orchestrator_entropy_threshold && allocated_steps >= 6;
        ThinkingDecision {
            effort,
            allocated_steps,
            escalate_to_orchestrator,
            remaining_budget: self.remaining_budget,
        }
    }
}

/// Candidate moment/region for GPT-Ada / Voyager style high-res re-inspection.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct MomentCandidate {
    pub index: usize,
    pub salience: f32,
    pub inspect_cost: usize,
}

/// Greedy value-density (`salience / cost`) re-inspection planner strictly enforcing budget.
#[allow(dead_code)]
pub fn select_reinspect_moments(candidates: &[MomentCandidate], budget: usize) -> Vec<usize> {
    let mut ranked: Vec<&MomentCandidate> = candidates
        .iter()
        .filter(|c| c.inspect_cost > 0 && c.salience > 0.0)
        .collect();
    ranked.sort_by(|a, b| {
        let da = a.salience / (a.inspect_cost as f32);
        let db = b.salience / (b.inspect_cost as f32);
        db.total_cmp(&da)
    });
    let mut used = 0usize;
    let mut chosen = Vec::new();
    for c in ranked {
        if used + c.inspect_cost <= budget {
            used += c.inspect_cost;
            chosen.push(c.index);
        }
    }
    chosen
}

#[cfg(test)]
mod tests {
    use super::{
        MomentCandidate, MythosThinkingController, ThinkingEffort, UnifiedMultimodalEncoder,
        select_reinspect_moments,
    };

    #[test]
    fn test_multimodal_rms_sphere_norm_and_adaptive_video_compression() {
        let enc = UnifiedMultimodalEncoder::new(16, 8, 0.25, 369);
        let img = enc.encode_image_patch(&[3.0, -2.0, 1.5, 0.5, -1.0, 4.0, 2.0, -0.5]);
        let img_norm = img.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((img_norm - (16.0f32).sqrt()).abs() < 1e-3);

        let aud = enc.encode_audio_patch(&[0.2, 0.4, -0.1, 0.9, 0.3, -0.7, 0.1, 0.5]);
        let aud_norm = aud.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((aud_norm - (16.0f32).sqrt()).abs() < 1e-3);

        // 6 frames: 4 static + 1 sudden spike + 1 static -> adaptive FPS merges static frames!
        let f_static = vec![1.0f32; 8];
        let f_spike = vec![1.0, -3.0, 2.5, -2.0, 3.0, -1.5, 2.0, -2.5];
        let frames = vec![
            f_static.clone(),
            f_static.clone(),
            f_static.clone(),
            f_static.clone(),
            f_spike,
            f_static,
        ];
        let res = enc.encode_video_adaptive(&frames, 4);
        assert!(res.joint_tokens.len() < frames.len());
        assert!(res.token_compression_ratio <= 0.51);
        assert!(res.selected_frame_indices.contains(&4));
    }

    #[test]
    fn test_mythos_adaptive_thinking_and_budget_termination() {
        let mut ctrl = MythosThinkingController::new(15, 0.70);
        let d1 = ctrl.plan_step(0.15, 0.01);
        assert_eq!(d1.effort, ThinkingEffort::Low);
        assert!(!d1.escalate_to_orchestrator);
        assert_eq!(d1.remaining_budget, 13);

        let d2 = ctrl.plan_step(0.90, 0.30);
        assert_eq!(d2.effort, ThinkingEffort::Max);
        assert!(d2.escalate_to_orchestrator);
        assert_eq!(d2.allocated_steps, 12);
        assert_eq!(d2.remaining_budget, 1);

        let d3 = ctrl.plan_step(0.95, 0.40);
        assert_eq!(d3.allocated_steps, 1);
        assert_eq!(d3.remaining_budget, 0);
    }

    #[test]
    fn test_voyager_reinspect_knapsack_density_budget() {
        let cands = [
            MomentCandidate {
                index: 1,
                salience: 4.0,
                inspect_cost: 4,
            }, // density 1.0
            MomentCandidate {
                index: 2,
                salience: 9.0,
                inspect_cost: 3,
            }, // density 3.0
            MomentCandidate {
                index: 3,
                salience: 4.0,
                inspect_cost: 2,
            }, // density 2.0
        ];
        let chosen = select_reinspect_moments(&cands, 5);
        assert_eq!(chosen, vec![2, 3]);
    }
}
