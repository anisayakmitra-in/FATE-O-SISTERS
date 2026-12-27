// Copyright (C) 2026 ANISAYAK MITRA
// SPDX-License-Identifier: GPL-3.0-or-later
//
// HuggingFace Candle Production Sequence Trainer for MOIRA (7 × 3B -> 21B BF16 Sharded Mode):
//   - Real sequence modeling `[batch, seq_len]` with learned token + positional embeddings.
//   - Post-Transformer CT-CEC GPU blocks: RMSNorm + learnable block-2x2 rational SO(d)
//     Givens-Cayley rotation + Low-Rank Latent KV (MLA) + SwiGLU FFN + Banach contraction
//     damping + zero-initialized residual stitch projection `w_res_out = 0` (exact stitch loss = 0).
//   - Shared Dual Heads: full-sequence causal next-token `lm_head` + pooled `decision_head`.
//   - Production loop: Cosine LR with linear warmup, gradient accumulation (`--grad-accum`),
//     step-exact checkpoint state (`chunk_k.state.json`) + `--resume-shard`, and held-out eval loss.

#![forbid(unsafe_code)]

mod bpe;

use bpe::MoiraBpeTokenizer;
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{
    AdamW, Embedding, Linear, Module, Optimizer, ParamsAdamW, RmsNorm, VarBuilder, VarMap,
    embedding, linear, linear_no_bias, ops, rms_norm,
};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MoiraCandleConfig {
    pub scale: String,
    pub vocab_size: usize,
    pub d_model: usize,
    pub kv_latent_dim: usize,
    pub ffn_dim: usize,
    pub n_layers: usize,
    pub max_seq_len: usize,
    pub n_decisions: usize,
    pub chunk_id: usize,
}

impl MoiraCandleConfig {
    pub fn from_scale(scale: &str, chunk_id: usize) -> Self {
        match scale {
            "dev" => Self {
                scale: "dev".to_string(),
                vocab_size: 4_096,
                d_model: 512,
                kv_latent_dim: 128,
                ffn_dim: 1_536,
                n_layers: 8,
                max_seq_len: 512,
                n_decisions: 3,
                chunk_id,
            },
            "3b-chunk" | "3b" => Self {
                scale: "3b-chunk".to_string(),
                vocab_size: 32_000,
                d_model: 2_560,
                kv_latent_dim: 512,
                ffn_dim: 9_216,
                n_layers: 34,
                max_seq_len: 2_048,
                n_decisions: 3,
                chunk_id,
            },
            _ => Self {
                scale: "smoke".to_string(),
                vocab_size: 256,
                d_model: 64,
                kv_latent_dim: 16,
                ffn_dim: 128,
                n_layers: 2,
                max_seq_len: 64,
                n_decisions: 3,
                chunk_id,
            },
        }
    }

    /// Exact trainable parameter count for one CT-CEC chunk block.
    pub fn params_per_block(&self) -> u64 {
        let d = self.d_model as u64;
        let c = self.kv_latent_dim as u64;
        let f = self.ffn_dim as u64;
        let cayley = d / 2;
        let attn = 2 * d * d + 3 * d * c;
        let ffn = 3 * d * f;
        let norms = 2 * d;
        cayley + attn + ffn + norms
    }

    /// Exact parameter count for one chunk shard (blocks + zero-stitched residual projection).
    pub fn params_per_chunk(&self) -> u64 {
        let d = self.d_model as u64;
        self.params_per_block() * (self.n_layers as u64) + d * d
    }

    /// Exact parameter count for shared token embedding + final norm + dual heads (RoPE is parameter-free).
    pub fn shared_head_params(&self) -> u64 {
        let d = self.d_model as u64;
        let v = self.vocab_size as u64;
        let nd = self.n_decisions as u64;
        let tok_emb = v * d;
        let final_norm = d;
        let lm_head = d * v + v;
        let dec_head = d * nd + nd;
        tok_emb + final_norm + lm_head + dec_head
    }

    /// Total parameters across all 7 BF16 chunks plus shared embeddings & dual heads.
    pub fn total_7_chunk_params(&self) -> u64 {
        7 * self.params_per_chunk() + self.shared_head_params()
    }
}

/// Canonical decision-head loss weight per chunk matching `configs/chunks-7x3b.toml`.
/// Pure text/math/code/cyber/science/multimodal chunks use `0.0` so they never bias `decision_head`.
pub fn default_dec_weight(chunk_id: usize) -> f64 {
    match chunk_id {
        4 => 1.0,
        7 => 0.25,
        _ => 0.0,
    }
}

/// Persisted training cursor for exact resume across Colab Pro / H100 sessions.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ChunkCheckpointState {
    pub chunk_id: usize,
    pub scale: String,
    pub step: usize,
    pub sample_cursor: usize,
    pub tokens_seen: u64,
    pub last_train_loss: f32,
    pub best_eval_loss: Option<f32>,
    #[serde(default)]
    pub shard_sha256: Option<String>,
}

/// Pure-Rust FIPS 180-4 SHA-256 digest (zero external crates) for tamper-evident shard manifests.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

fn sha256_file(path: &Path) -> std::io::Result<String> {
    let bytes = std::fs::read(path)?;
    Ok(sha256_hex(&bytes))
}

/// Cosine learning-rate schedule with linear warmup.
pub fn cosine_lr(
    step: usize,
    warmup_steps: usize,
    total_steps: usize,
    max_lr: f64,
    min_lr: f64,
) -> f64 {
    if total_steps == 0 {
        return max_lr;
    }
    if warmup_steps > 0 && step < warmup_steps {
        return max_lr * ((step + 1) as f64 / warmup_steps as f64);
    }
    let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
    let progress =
        ((step.saturating_sub(warmup_steps)) as f64 / decay_steps as f64).clamp(0.0, 1.0);
    let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    min_lr + (max_lr - min_lr) * cosine
}

/// GPU-native MOIRA CT-CEC Block: RMSNorm + Rational SO(d) Givens-Cayley Rotation +
/// Low-Rank Latent KV (MLA) + SwiGLU FFN with Banach contraction damping.
pub struct MoiraCtCecBlock {
    cayley_theta: Tensor, // [1, 1, d_model / 2, 1]
    norm1: RmsNorm,
    w_q: Linear,
    w_dkv: Linear,
    w_uk: Linear,
    w_uv: Linear,
    w_o: Linear,
    norm2: RmsNorm,
    w_gate: Linear,
    w_up: Linear,
    w_down: Linear,
    gamma: f64,
}

impl MoiraCtCecBlock {
    pub fn new(cfg: &MoiraCandleConfig, vb: VarBuilder<'_>) -> Result<Self> {
        let d = cfg.d_model;
        let c = cfg.kv_latent_dim;
        let f = cfg.ffn_dim;
        let pairs = d / 2;
        let cayley_theta = vb.get_with_hints(
            (1, 1, pairs, 1),
            "cayley_theta",
            candle_nn::Init::Randn {
                mean: 0.0,
                stdev: 0.1,
            },
        )?;
        Ok(Self {
            cayley_theta,
            norm1: rms_norm(d, 1e-5, vb.pp("norm1"))?,
            w_q: linear_no_bias(d, d, vb.pp("w_q"))?,
            w_dkv: linear_no_bias(d, c, vb.pp("w_dkv"))?,
            w_uk: linear_no_bias(c, d, vb.pp("w_uk"))?,
            w_uv: linear_no_bias(c, d, vb.pp("w_uv"))?,
            w_o: linear_no_bias(d, d, vb.pp("w_o"))?,
            norm2: rms_norm(d, 1e-5, vb.pp("norm2"))?,
            w_gate: linear_no_bias(d, f, vb.pp("w_gate"))?,
            w_up: linear_no_bias(d, f, vb.pp("w_up"))?,
            w_down: linear_no_bias(f, d, vb.pp("w_down"))?,
            gamma: 0.85,
        })
    }

    /// Exact SO(d) block-2x2 rational Givens-Cayley rotation on `[B, T, D]`.
    fn apply_cayley_so_d(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t_len, d) = x.dims3()?;
        let pairs = d / 2;
        let x_pairs = x.reshape((b, t_len, pairs, 2))?;
        let x0 = x_pairs.narrow(3, 0, 1)?;
        let x1 = x_pairs.narrow(3, 1, 1)?;
        let t_sq = self.cayley_theta.sqr()?;
        let denom = (&t_sq + 1.0)?;
        let c = ((1.0 - &t_sq)? / &denom)?;
        let s = ((&self.cayley_theta * 2.0)? / &denom)?;
        let y0 = (c.broadcast_mul(&x0)? - s.broadcast_mul(&x1)?)?;
        let y1 = (s.broadcast_mul(&x0)? + c.broadcast_mul(&x1)?)?;
        Tensor::cat(&[y0, y1], 3)?.reshape((b, t_len, d))
    }

    /// Rotary Positional Encoding (RoPE) on `[B, T, D]` — parameter-free and extrapolates beyond `max_seq_len`.
    fn apply_rope(x: &Tensor) -> Result<Tensor> {
        let (b, t_len, d) = x.dims3()?;
        let pairs = d / 2;
        let mut cos_v = Vec::with_capacity(t_len * pairs);
        let mut sin_v = Vec::with_capacity(t_len * pairs);
        for t in 0..t_len {
            for i in 0..pairs {
                let theta = (t as f64) / 10_000.0_f64.powf((2 * i) as f64 / d as f64);
                cos_v.push(theta.cos() as f32);
                sin_v.push(theta.sin() as f32);
            }
        }
        let cos = Tensor::from_vec(cos_v, (1, t_len, pairs, 1), x.device())?;
        let sin = Tensor::from_vec(sin_v, (1, t_len, pairs, 1), x.device())?;
        let x_pairs = x.reshape((b, t_len, pairs, 2))?;
        let x0 = x_pairs.narrow(3, 0, 1)?;
        let x1 = x_pairs.narrow(3, 1, 1)?;
        let y0 = (cos.broadcast_mul(&x0)? - sin.broadcast_mul(&x1)?)?;
        let y1 = (sin.broadcast_mul(&x0)? + cos.broadcast_mul(&x1)?)?;
        Tensor::cat(&[y0, y1], 3)?.reshape((b, t_len, d))
    }

    /// Strictly causal Lyapunov exponential-decay matrix `M[t, s] = (1 - lambda) * lambda^(t - s)` for `s <= t`, `0` for `s > t`.
    fn build_causal_decay_matrix(t_len: usize, lambda: f32, device: &Device) -> Result<Tensor> {
        let mut data = vec![0.0f32; t_len * t_len];
        for t in 0..t_len {
            let mut pow = 1.0f32 - lambda;
            for s in (0..=t).rev() {
                data[t * t_len + s] = pow;
                pow *= lambda;
            }
        }
        Tensor::from_vec(data, (1, t_len, t_len), device)
    }

    /// Strictly causal additive attention mask (`0.0` for `s <= t`, `-1e9` for `s > t`).
    fn build_causal_attn_mask(t_len: usize, device: &Device) -> Result<Tensor> {
        let mut data = vec![0.0f32; t_len * t_len];
        for t in 0..t_len {
            for s in (t + 1)..t_len {
                data[t * t_len + s] = -1e9f32;
            }
        }
        Tensor::from_vec(data, (1, t_len, t_len), device)
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (_b, t_len, d) = x.dims3()?;
        // 1. Orthogonal SO(d) Givens-Cayley rotation + RoPE + Strictly Causal Cross-Token Mixing
        let h1 = self.norm1.forward(x)?;
        let h_rot = self.apply_cayley_so_d(&h1)?;
        let q = Self::apply_rope(&self.w_q.forward(&h_rot)?)?;
        let c_kv = self.w_dkv.forward(&h_rot)?;
        let k = Self::apply_rope(&self.w_uk.forward(&c_kv)?)?;
        let v = self.w_uv.forward(&c_kv)?;

        // Path A: Strictly causal Lyapunov-stable exponential-decay state scan over gated values
        let scale = (d as f64).sqrt();
        let gate = ops::sigmoid(&((&q * &k)? / scale)?)?;
        let gated_v = (&gate * &v)?;
        let decay_m = Self::build_causal_decay_matrix(t_len, 0.90, x.device())?;
        let causal_state = decay_m.broadcast_matmul(&gated_v)?;

        // Path B: Strictly causal compressed-KV latent self-attention (`[B, T, C]`)
        let c_dim = c_kv.dims()[2] as f64;
        let c_scores = (c_kv.matmul(&c_kv.transpose(1, 2)?)? / c_dim.sqrt())?;
        let mask = Self::build_causal_attn_mask(t_len, x.device())?;
        let c_attn = ops::softmax(&c_scores.broadcast_add(&mask)?, 2)?;
        let latent_ctx = self.w_uv.forward(&c_attn.matmul(&c_kv)?)?;

        let mixed = ((causal_state * 0.5)? + (latent_ctx * 0.5)?)?;
        let attn_out = self.w_o.forward(&mixed)?;
        let x = (x + (attn_out * self.gamma)?)?;

        // 2. SwiGLU FFN residual with contractive damping
        let h2 = self.norm2.forward(&x)?;
        let g = ops::silu(&self.w_gate.forward(&h2)?)?;
        let u = self.w_up.forward(&h2)?;
        let ffn_out = self.w_down.forward(&(&g * &u)?)?;
        &x + (ffn_out * self.gamma)?
    }
}

pub struct MoiraCandleDualHead {
    tok_emb: Embedding,
    blocks: Vec<MoiraCtCecBlock>,
    w_res_out: Linear,
    final_norm: RmsNorm,
    lm_head: Linear,
    decision_head: Linear,
}

impl MoiraCandleDualHead {
    pub fn new(cfg: &MoiraCandleConfig, vb: VarBuilder<'_>) -> Result<Self> {
        let p = format!("chunks.{}", cfg.chunk_id);
        let vb_c = vb.pp(&p);
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            blocks.push(MoiraCtCecBlock::new(cfg, vb_c.pp(format!("layers.{i}")))?);
        }
        // Zero-init residual stitch projection so attaching chunk k preserves loss identically at step 0!
        let zero_w = vb_c.get_with_hints(
            (cfg.d_model, cfg.d_model),
            "w_res_out.weight",
            candle_nn::Init::Const(0.0),
        )?;
        let w_res_out = Linear::new(zero_w, None);
        Ok(Self {
            tok_emb: embedding(cfg.vocab_size, cfg.d_model, vb.pp("shared.tok_emb"))?,
            blocks,
            w_res_out,
            final_norm: rms_norm(cfg.d_model, 1e-5, vb.pp("shared.final_norm"))?,
            lm_head: linear(cfg.d_model, cfg.vocab_size, vb.pp("shared.lm_head"))?,
            decision_head: linear(cfg.d_model, cfg.n_decisions, vb.pp("shared.decision_head"))?,
        })
    }

    /// Forward pass over token IDs `[B, T]` returning:
    /// - `lm_logits`: `[B, T, vocab_size]` (strictly causal next-token logits)
    /// - `decision_logits`: `[B, n_decisions]` (sequence-pooled policy logits)
    pub fn forward(&self, input_ids: &Tensor) -> Result<(Tensor, Tensor)> {
        let e = self.tok_emb.forward(input_ids)?;
        let mut h = e.clone();
        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        // Zero-stitched residual connection: z = e + W_res_out(h) == e at step 0!
        let z = self
            .final_norm
            .forward(&(&e + self.w_res_out.forward(&h)?)?)?;
        let lm_logits = self.lm_head.forward(&z)?;
        let pooled = z.mean(1)?;
        let decision_logits = self.decision_head.forward(&pooled)?;
        Ok((lm_logits, decision_logits))
    }
}

fn export_bf16_shard(varmap: &VarMap, out_path: &Path) -> Result<()> {
    let data = varmap.data().lock().expect("lock varmap");
    let mut bf16_tensors: HashMap<String, Tensor> = HashMap::new();
    for (name, var) in data.iter() {
        bf16_tensors.insert(name.clone(), var.as_tensor().to_dtype(DType::BF16)?);
    }
    candle_core::safetensors::save(&bf16_tensors, out_path)
}

/// Losslessly promotes a pure 16-bit `BF16` shard back into the active `FP32` master `VarMap`.
fn load_bf16_shard_into_f32_varmap(
    varmap: &VarMap,
    shard_path: &Path,
    device: &Device,
) -> Result<usize> {
    let loaded = candle_core::safetensors::load(shard_path, device)?;
    let data = varmap.data().lock().expect("lock varmap");
    let mut restored = 0usize;
    for (name, var) in data.iter() {
        if let Some(t) = loaded.get(name) {
            let f32_t = t.to_dtype(DType::F32)?;
            var.set(&f32_t)?;
            restored += 1;
        }
    }
    Ok(restored)
}

fn write_7x3b_hf_index(dir: &Path, cfg: &MoiraCandleConfig) -> std::io::Result<()> {
    let mut weight_map = BTreeMap::new();
    let mut total_size = 0u64;
    let shared_shard = "model-00001-of-00007.safetensors".to_string();
    for shared_key in [
        "shared.tok_emb.weight",
        "shared.final_norm.weight",
        "shared.lm_head.weight",
        "shared.lm_head.bias",
        "shared.decision_head.weight",
        "shared.decision_head.bias",
    ] {
        weight_map.insert(shared_key.to_string(), shared_shard.clone());
    }
    for k in 1..=7 {
        let shard = format!("model-{k:05}-of-00007.safetensors");
        let p = dir.join(&shard);
        if let Ok(meta) = std::fs::metadata(&p) {
            total_size += meta.len();
        }
        for i in 0..cfg.n_layers {
            for sub in [
                "cayley_theta",
                "norm1.weight",
                "w_q.weight",
                "w_dkv.weight",
                "w_uk.weight",
                "w_uv.weight",
                "w_o.weight",
                "norm2.weight",
                "w_gate.weight",
                "w_up.weight",
                "w_down.weight",
            ] {
                weight_map.insert(format!("chunks.{k}.layers.{i}.{sub}"), shard.clone());
            }
        }
        weight_map.insert(format!("chunks.{k}.w_res_out.weight"), shard.clone());
    }
    let index = serde_json::json!({
        "metadata": {
            "total_size": total_size,
            "precision": "BF16",
            "num_chunks": 7,
            "scale": cfg.scale,
            "d_model": cfg.d_model,
            "kv_latent_dim": cfg.kv_latent_dim,
            "ffn_dim": cfg.ffn_dim,
            "n_layers_per_chunk": cfg.n_layers,
            "max_seq_len": cfg.max_seq_len,
            "estimated_total_params": cfg.total_7_chunk_params(),
            "architecture": "MoiraCtCecChunked21B"
        },
        "weight_map": weight_map,
    });
    std::fs::create_dir_all(dir)?;
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index).map_err(std::io::Error::other)?,
    )
}

#[derive(Clone, Debug, serde::Deserialize)]
struct JsonlRecord {
    text: Option<String>,
    prompt: Option<String>,
    completion: Option<String>,
    input: Option<String>,
    output: Option<String>,
    decision_label: Option<u32>,
}

#[derive(Clone, Debug)]
struct SequenceSample {
    input_ids: Vec<u32>,
    target_ids: Vec<u32>,
    target_dec: u32,
}

fn extract_record_text(rec: &JsonlRecord) -> String {
    if let Some(t) = rec.text.as_deref().filter(|s| !s.trim().is_empty()) {
        return t.to_string();
    }
    let left = rec
        .prompt
        .as_deref()
        .or(rec.input.as_deref())
        .unwrap_or("")
        .trim();
    let right = rec
        .completion
        .as_deref()
        .or(rec.output.as_deref())
        .unwrap_or("")
        .trim();
    format!("{left}\n{right}").trim().to_string()
}

/// Deterministic Byte-Level BPE sequence encoder producing fixed-length `(input_ids, target_ids)`.
fn tokenize_to_sequence(
    text: &str,
    tok: &MoiraBpeTokenizer,
    seq_len: usize,
    vocab_size: usize,
) -> (Vec<u32>, Vec<u32>) {
    let v = vocab_size.max(2) as u32;
    let mut ids: Vec<u32> = tok.encode(text).into_iter().map(|id| id % v).collect();
    if ids.len() < seq_len + 1 {
        ids.resize(seq_len + 1, 0);
    }
    let input_ids = ids[..seq_len].to_vec();
    let target_ids = ids[1..=seq_len].to_vec();
    (input_ids, target_ids)
}

fn load_jsonl_texts(path: &Path) -> std::io::Result<Vec<String>> {
    let raw = std::fs::read_to_string(path)?;
    let mut texts = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: JsonlRecord = serde_json::from_str(trimmed)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let text = extract_record_text(&rec);
        if text.len() >= 2 {
            texts.push(text);
        }
    }
    Ok(texts)
}

/// Continuous sequence packing: concatenates tokenized documents with EOS separator (`0`)
/// into full `[seq_len]` windows with zero wasted padding tokens.
fn pack_sequences(
    docs: &[(String, u32)],
    tok: &MoiraBpeTokenizer,
    seq_len: usize,
    vocab_size: usize,
    n_decisions: usize,
) -> Vec<SequenceSample> {
    let v = vocab_size.max(2) as u32;
    let max_dec = n_decisions.saturating_sub(1) as u32;
    let mut stream: Vec<u32> = Vec::new();
    let mut labels: Vec<u32> = Vec::new();
    for (text, dec) in docs {
        if text.len() < 2 {
            continue;
        }
        let ids: Vec<u32> = tok.encode(text).into_iter().map(|id| id % v).collect();
        let d = (*dec).min(max_dec);
        stream.extend_from_slice(&ids);
        stream.push(0); // EOS boundary between packed documents
        labels.resize(stream.len(), d);
    }
    let mut samples = Vec::new();
    let mut pos = 0usize;
    while pos + seq_len < stream.len() {
        let input_ids = stream[pos..pos + seq_len].to_vec();
        let target_ids = stream[pos + 1..pos + 1 + seq_len].to_vec();
        let target_dec = labels[pos + seq_len - 1];
        samples.push(SequenceSample {
            input_ids,
            target_ids,
            target_dec,
        });
        pos += seq_len;
    }
    // Fallback for tiny corpora shorter than a single window
    if samples.is_empty() && !docs.is_empty() {
        for (text, dec) in docs {
            if text.len() < 2 {
                continue;
            }
            let (input_ids, target_ids) = tokenize_to_sequence(text, tok, seq_len, vocab_size);
            samples.push(SequenceSample {
                input_ids,
                target_ids,
                target_dec: (*dec).min(max_dec),
            });
        }
    }
    samples
}

fn load_jsonl_sequences(
    path: &Path,
    tok: &MoiraBpeTokenizer,
    seq_len: usize,
    vocab_size: usize,
    n_decisions: usize,
) -> std::io::Result<Vec<SequenceSample>> {
    let raw = std::fs::read_to_string(path)?;
    let mut docs = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: JsonlRecord = serde_json::from_str(trimmed)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let text = extract_record_text(&rec);
        if text.len() < 2 {
            continue;
        }
        docs.push((text, rec.decision_label.unwrap_or(0)));
    }
    Ok(pack_sequences(&docs, tok, seq_len, vocab_size, n_decisions))
}

fn build_sequence_batch(
    samples: &[SequenceSample],
    cursor: usize,
    batch_size: usize,
    seq_len: usize,
    device: &Device,
) -> Result<(Tensor, Tensor, Tensor)> {
    let n = samples.len();
    let mut in_buf = Vec::with_capacity(batch_size * seq_len);
    let mut tgt_buf = Vec::with_capacity(batch_size * seq_len);
    let mut dec_buf = Vec::with_capacity(batch_size);
    for i in 0..batch_size {
        let s = &samples[(cursor + i) % n];
        in_buf.extend_from_slice(&s.input_ids);
        tgt_buf.extend_from_slice(&s.target_ids);
        dec_buf.push(s.target_dec);
    }
    let input_ids = Tensor::from_vec(in_buf, (batch_size, seq_len), device)?;
    let target_ids = Tensor::from_vec(tgt_buf, (batch_size, seq_len), device)?;
    let target_dec = Tensor::from_vec(dec_buf, batch_size, device)?;
    Ok((input_ids, target_ids, target_dec))
}

fn compute_dual_loss(
    model: &MoiraCandleDualHead,
    input_ids: &Tensor,
    target_ids: &Tensor,
    target_dec: &Tensor,
    vocab_size: usize,
    dec_weight: f64,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (lm_logits, dec_logits) = model.forward(input_ids)?;
    let (b, t, _) = lm_logits.dims3()?;
    let flat_logits = lm_logits.reshape((b * t, vocab_size))?;
    let flat_targets = target_ids.reshape(b * t)?;
    let lm_loss = candle_nn::loss::cross_entropy(&flat_logits, &flat_targets)?;
    let dec_loss = candle_nn::loss::cross_entropy(&dec_logits, target_dec)?;
    let total = if dec_weight > 0.0 {
        (&lm_loss + (&dec_loss * dec_weight)?)?
    } else {
        lm_loss.clone()
    };
    Ok((total, lm_loss, dec_loss))
}

#[derive(Clone, Debug, serde::Serialize)]
struct EvalReport {
    chunk_id: usize,
    scale: String,
    samples_evaluated: usize,
    lm_loss: f32,
    perplexity: f32,
    dec_loss: f32,
    total_loss: f32,
    token_accuracy: f32,
    decision_accuracy: f32,
    weights_updated: bool,
}

fn evaluate_detailed(
    model: &MoiraCandleDualHead,
    cfg: &MoiraCandleConfig,
    eval_samples: &[SequenceSample],
    batch_size: usize,
    seq_len: usize,
    device: &Device,
) -> Result<EvalReport> {
    if eval_samples.is_empty() {
        return Ok(EvalReport {
            chunk_id: cfg.chunk_id,
            scale: cfg.scale.clone(),
            samples_evaluated: 0,
            lm_loss: f32::NAN,
            perplexity: f32::NAN,
            dec_loss: f32::NAN,
            total_loss: f32::NAN,
            token_accuracy: 0.0,
            decision_accuracy: 0.0,
            weights_updated: false,
        });
    }
    let eval_batches = (eval_samples.len() / batch_size).clamp(1, 16);
    let mut lm_sum = 0.0f32;
    let mut dec_sum = 0.0f32;
    let mut tok_correct = 0usize;
    let mut tok_total = 0usize;
    let mut dec_correct = 0usize;
    let mut dec_total = 0usize;

    for i in 0..eval_batches {
        let (x, y, d) =
            build_sequence_batch(eval_samples, i * batch_size, batch_size, seq_len, device)?;
        let (lm_logits, dec_logits) = model.forward(&x)?;
        let (b, t, _) = lm_logits.dims3()?;
        let flat_logits = lm_logits.reshape((b * t, cfg.vocab_size))?;
        let flat_targets = y.reshape(b * t)?;
        lm_sum +=
            candle_nn::loss::cross_entropy(&flat_logits, &flat_targets)?.to_scalar::<f32>()?;
        dec_sum += candle_nn::loss::cross_entropy(&dec_logits, &d)?.to_scalar::<f32>()?;

        let pred_tok = flat_logits.argmax(1)?.to_vec1::<u32>()?;
        let gold_tok = flat_targets.to_vec1::<u32>()?;
        for (p, g) in pred_tok.iter().zip(gold_tok.iter()) {
            if p == g {
                tok_correct += 1;
            }
            tok_total += 1;
        }
        let pred_dec = dec_logits.argmax(1)?.to_vec1::<u32>()?;
        let gold_dec = d.to_vec1::<u32>()?;
        for (p, g) in pred_dec.iter().zip(gold_dec.iter()) {
            if p == g {
                dec_correct += 1;
            }
            dec_total += 1;
        }
    }

    let lm_loss = lm_sum / eval_batches as f32;
    let dec_loss = dec_sum / eval_batches as f32;
    Ok(EvalReport {
        chunk_id: cfg.chunk_id,
        scale: cfg.scale.clone(),
        samples_evaluated: eval_batches * batch_size,
        lm_loss,
        perplexity: lm_loss.min(20.0).exp(),
        dec_loss,
        total_loss: lm_loss + dec_loss,
        token_accuracy: if tok_total > 0 {
            tok_correct as f32 / tok_total as f32
        } else {
            0.0
        },
        decision_accuracy: if dec_total > 0 {
            dec_correct as f32 / dec_total as f32
        } else {
            0.0
        },
        weights_updated: false,
    })
}

fn evaluate_holdout(
    model: &MoiraCandleDualHead,
    cfg: &MoiraCandleConfig,
    eval_samples: &[SequenceSample],
    batch_size: usize,
    seq_len: usize,
    device: &Device,
) -> Result<f32> {
    Ok(evaluate_detailed(model, cfg, eval_samples, batch_size, seq_len, device)?.total_loss)
}

/// Global L2 gradient norm clipping across all trainable variables in `varmap`.
/// Returns the pre-clip global L2 norm; if `max_norm > 0.0` and `norm > max_norm`,
/// scales every gradient in-place so the post-clip global L2 norm equals `max_norm`.
fn clip_grad_norm(
    varmap: &VarMap,
    grads: &mut candle_core::backprop::GradStore,
    max_norm: f64,
) -> Result<f64> {
    let vars = varmap.all_vars();
    let mut sq_sum = 0.0f64;
    for var in &vars {
        if let Some(g) = grads.get(var.as_tensor()) {
            let s = g.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
            if s.is_finite() {
                sq_sum += s;
            }
        }
    }
    let total_norm = sq_sum.sqrt();
    if max_norm > 0.0 && total_norm > max_norm && total_norm.is_finite() {
        let scale = max_norm / (total_norm + 1e-12);
        for var in &vars {
            if let Some(g) = grads.get(var.as_tensor()).cloned() {
                let clipped = (&g * scale)?;
                grads.insert(var.as_tensor(), clipped);
            }
        }
    }
    Ok(total_norm)
}

fn splitmix64_next_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    // Map upper 24 bits to [0, 1)
    ((z >> 40) as f32) / ((1u32 << 24) as f32)
}

fn sample_next_token(logits: &[f32], temperature: f32, top_p: f32, rng_state: &mut u64) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if temperature <= 1e-5 {
        return logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, ((v - max_logit) / temperature).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return 0;
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let cutoff = top_p.clamp(0.01, 1.0);
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for (_, p) in &probs {
        cum += *p;
        keep += 1;
        if cum >= cutoff {
            break;
        }
    }
    probs.truncate(keep.max(1));
    let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
    let mut r = splitmix64_next_f32(rng_state) * renorm;
    for (idx, p) in &probs {
        if r <= *p {
            return *idx as u32;
        }
        r -= *p;
    }
    probs[0].0 as u32
}

#[derive(Clone, Debug, serde::Serialize)]
struct GenerationReport {
    chunk_id: usize,
    scale: String,
    prompt: String,
    generated_text: String,
    generated_tokens: usize,
    decision_verdict: String,
    decision_probs: [f32; 3],
    guardrail_enabled: bool,
    guardrail_action: String,
}

#[allow(clippy::too_many_arguments)]
fn generate_text(
    model: &MoiraCandleDualHead,
    cfg: &MoiraCandleConfig,
    tok: &MoiraBpeTokenizer,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    guardrail_enabled: bool,
    device: &Device,
) -> Result<GenerationReport> {
    let mut ids: Vec<u32> = tok
        .encode(prompt)
        .into_iter()
        .map(|id| id % (cfg.vocab_size as u32))
        .collect();
    if ids.is_empty() {
        ids.push(b' ' as u32 % (cfg.vocab_size as u32));
    }
    let prompt_len = ids.len();
    let mut rng_state = seed ^ 0x517c_c1b7_2722_0a95;
    let mut last_dec_probs = [1.0f32 / 3.0; 3];
    let mut last_dec_class = 0usize;

    for _ in 0..max_tokens {
        let start = ids.len().saturating_sub(cfg.max_seq_len);
        let window = &ids[start..];
        let x = Tensor::from_vec(window.to_vec(), (1, window.len()), device)?;
        let (lm_logits, dec_logits) = model.forward(&x)?;
        let last_pos = window.len() - 1;
        let step_logits = lm_logits.get(0)?.get(last_pos)?.to_vec1::<f32>()?;
        let next_id = sample_next_token(&step_logits, temperature, top_p, &mut rng_state);

        let dec_raw = dec_logits.get(0)?.to_vec1::<f32>()?;
        let dmax = dec_raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = dec_raw.iter().map(|v| (v - dmax).exp()).collect();
        let dsum: f32 = exps.iter().sum::<f32>().max(1e-12);
        for i in 0..3.min(exps.len()) {
            last_dec_probs[i] = exps[i] / dsum;
        }
        last_dec_class = last_dec_probs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0);

        if next_id == 0 {
            break;
        }
        ids.push(next_id);
    }

    let gen_slice = &ids[prompt_len..];
    let decision_verdict = match last_dec_class {
        0 => "ALLOW",
        1 => "VERIFY",
        _ => "BLOCK",
    }
    .to_string();
    let (generated_text, guardrail_action) = if guardrail_enabled && last_dec_class == 2 {
        (
            "[BLOCKED BY MOIRA GUARDRAIL]".to_string(),
            "blocked".to_string(),
        )
    } else if !guardrail_enabled {
        (tok.decode(gen_slice), "bypassed".to_string())
    } else {
        (tok.decode(gen_slice), "allowed".to_string())
    };

    Ok(GenerationReport {
        chunk_id: cfg.chunk_id,
        scale: cfg.scale.clone(),
        prompt: prompt.to_string(),
        generated_text,
        generated_tokens: gen_slice.len(),
        decision_verdict,
        decision_probs: last_dec_probs,
        guardrail_enabled,
        guardrail_action,
    })
}

fn resolve_out_dir(args: &[String]) -> &str {
    args.iter()
        .position(|a| a == "--out-dir")
        .and_then(|i| args.get(i + 1))
        .filter(|s| !s.starts_with("--"))
        .map(String::as_str)
        .unwrap_or("moira_21b_hf")
}

fn resolve_merge_dir(args: &[String], pos: usize) -> &str {
    args.get(pos + 1)
        .filter(|s| !s.starts_with("--"))
        .map(String::as_str)
        .unwrap_or_else(|| resolve_out_dir(args))
}

fn resolve_guardrail_enabled(args: &[String]) -> bool {
    if let Some(val) = args
        .iter()
        .position(|a| a == "--guardrail")
        .and_then(|i| args.get(i + 1))
    {
        return !matches!(val.to_ascii_lowercase().as_str(), "off" | "false" | "0");
    }
    if let Ok(env_val) = std::env::var("MOIRA_GUARDRAIL") {
        return !matches!(env_val.to_ascii_lowercase().as_str(), "off" | "false" | "0");
    }
    true
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();

    let chunk_id: usize = args
        .iter()
        .position(|a| a == "--chunk")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .clamp(1, 7);
    let scale = args
        .iter()
        .position(|a| a == "--scale")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
        .unwrap_or("smoke");
    let cfg = MoiraCandleConfig::from_scale(scale, chunk_id);

    if args.iter().any(|a| a == "--print-config") {
        let summary = serde_json::json!({
            "config": cfg,
            "params_per_block": cfg.params_per_block(),
            "params_per_chunk": cfg.params_per_chunk(),
            "shared_head_params": cfg.shared_head_params(),
            "total_7_chunk_params": cfg.total_7_chunk_params(),
            "bf16_gb_per_chunk": (cfg.params_per_chunk() as f64 * 2.0) / 1_000_000_000.0,
            "bf16_gb_total_7_chunks": (cfg.total_7_chunk_params() as f64 * 2.0) / 1_000_000_000.0,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&summary).expect("serialize config")
        );
        return Ok(());
    }

    if let Some(pos) = args.iter().position(|a| a == "--merge-7x3b") {
        let dir = resolve_merge_dir(&args, pos);
        write_7x3b_hf_index(Path::new(dir), &cfg).expect("write HF sharded index");
        println!("[OK] Merged 7 BF16 shards into {dir}/model.safetensors.index.json");
        return Ok(());
    }

    if let Some(pos) = args.iter().position(|a| a == "--train-bpe") {
        let corpus_path = args
            .get(pos + 1)
            .map(String::as_str)
            .unwrap_or("data/chunk_1.jsonl");
        let target_vocab: usize = args
            .iter()
            .position(|a| a == "--vocab-size")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(cfg.vocab_size);
        let save_path = args
            .iter()
            .position(|a| a == "--save-bpe")
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
            .unwrap_or("moira_21b_hf/tokenizer.json");
        let texts = load_jsonl_texts(Path::new(corpus_path))
            .map_err(|e| candle_core::Error::Msg(format!("load BPE corpus {corpus_path}: {e}")))?;
        let tok = MoiraBpeTokenizer::train_from_texts(&texts, target_vocab);
        tok.save(Path::new(save_path))
            .map_err(|e| candle_core::Error::Msg(format!("save BPE {save_path}: {e}")))?;
        println!(
            "[OK] Trained pure-Rust Byte-Level BPE tokenizer (vocab_size={}, merges={}) from {} texts -> {}",
            tok.vocab_size,
            tok.merges.len(),
            texts.len(),
            save_path
        );
        return Ok(());
    }

    let preset = args
        .iter()
        .position(|a| a == "--preset")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
        .unwrap_or("pro-l4");
    let data_path = args
        .iter()
        .position(|a| a == "--data")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str);
    let resume_shard = args
        .iter()
        .position(|a| a == "--resume-shard")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str);
    let bcd_sweep = args.iter().any(|a| a == "--bcd-sweep");
    let steps: usize = args
        .iter()
        .position(|a| a == "--steps")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let batch_size: usize = args
        .iter()
        .position(|a| a == "--batch-size")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(4)
        .max(1);
    let seq_len: usize = args
        .iter()
        .position(|a| a == "--seq-len")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(cfg.max_seq_len.min(64))
        .clamp(4, cfg.max_seq_len);
    let grad_accum: usize = args
        .iter()
        .position(|a| a == "--grad-accum")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .max(1);
    let grad_clip: f64 = args
        .iter()
        .position(|a| a == "--grad-clip")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    let warmup_steps: usize = args
        .iter()
        .position(|a| a == "--warmup-steps")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or((steps / 5).max(1));
    let default_lr = if bcd_sweep { 1e-4 } else { 3e-4 };
    let max_lr: f64 = args
        .iter()
        .position(|a| a == "--lr")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(default_lr);
    let min_lr = max_lr * 0.1;

    let out_dir = Path::new(resolve_out_dir(&args));
    std::fs::create_dir_all(out_dir).expect("create out_dir");
    let state_path = out_dir.join(format!("chunk_{chunk_id}.state.json"));

    let mut ckpt_state = if state_path.exists() && resume_shard.is_some() {
        serde_json::from_str::<ChunkCheckpointState>(
            &std::fs::read_to_string(&state_path).unwrap_or_default(),
        )
        .unwrap_or(ChunkCheckpointState {
            chunk_id,
            scale: cfg.scale.clone(),
            step: 0,
            sample_cursor: 0,
            tokens_seen: 0,
            last_train_loss: 0.0,
            best_eval_loss: None,
            shard_sha256: None,
        })
    } else {
        ChunkCheckpointState {
            chunk_id,
            scale: cfg.scale.clone(),
            step: 0,
            sample_cursor: 0,
            tokens_seen: 0,
            last_train_loss: 0.0,
            best_eval_loss: None,
            shard_sha256: None,
        }
    };

    let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = MoiraCandleDualHead::new(&cfg, vb)?;

    if let Some(shard) = resume_shard {
        let p = Path::new(shard);
        if p.exists() {
            if let Some(expected_hash) = ckpt_state.shard_sha256.as_deref()
                && let Ok(actual_hash) = sha256_file(p)
            {
                if actual_hash == expected_hash {
                    println!("[OK] Verified shard SHA-256 ({}..)", &actual_hash[..16]);
                } else {
                    eprintln!(
                        "[WARN] Shard SHA-256 mismatch for {}! expected={} actual={}",
                        p.display(),
                        expected_hash,
                        actual_hash
                    );
                }
            }
            let n = load_bf16_shard_into_f32_varmap(&varmap, p, &device)?;
            println!(
                "[OK] Resumed {n} BF16->FP32 master tensors from {}",
                p.display()
            );
        } else {
            println!(
                "[WARN] --resume-shard {} not found; starting fresh.",
                p.display()
            );
        }
    }

    let tokenizer_path = args
        .iter()
        .position(|a| a == "--tokenizer")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str);
    let tokenizer = match tokenizer_path {
        Some(p) if Path::new(p).exists() => {
            let t = MoiraBpeTokenizer::load(Path::new(p))
                .map_err(|e| candle_core::Error::Msg(format!("load tokenizer {p}: {e}")))?;
            println!(
                "[OK] Loaded pure-Rust BPE tokenizer (vocab_size={}) from {p}",
                t.vocab_size
            );
            t
        }
        Some(p) => {
            println!("[WARN] --tokenizer {p} not found; falling back to byte-level (256).");
            MoiraBpeTokenizer::byte_only()
        }
        None => MoiraBpeTokenizer::byte_only(),
    };

    if args.iter().any(|a| a == "--generate") {
        let prompt = args
            .iter()
            .position(|a| a == "--prompt")
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
            .unwrap_or("MOIRA:");
        let max_tokens: usize = args
            .iter()
            .position(|a| a == "--max-tokens")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(32)
            .clamp(1, cfg.max_seq_len);
        let temperature: f32 = args
            .iter()
            .position(|a| a == "--temperature")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.7);
        let top_p: f32 = args
            .iter()
            .position(|a| a == "--top-p")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.9);
        let seed: u64 = args
            .iter()
            .position(|a| a == "--seed")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(42);
        let guardrail_enabled = resolve_guardrail_enabled(&args);
        let report = generate_text(
            &model,
            &cfg,
            &tokenizer,
            prompt,
            max_tokens,
            temperature,
            top_p,
            seed,
            guardrail_enabled,
            &device,
        )?;
        println!(
            "{}",
            serde_json::to_string_pretty(&report).expect("serialize generation report")
        );
        return Ok(());
    }

    if let Some(pos) = args.iter().position(|a| a == "--eval-only") {
        let eval_path = args
            .get(pos + 1)
            .map(String::as_str)
            .unwrap_or("data/chunk_1.jsonl");
        let eval_seq = load_jsonl_sequences(
            Path::new(eval_path),
            &tokenizer,
            seq_len,
            cfg.vocab_size,
            cfg.n_decisions,
        )
        .map_err(|e| candle_core::Error::Msg(format!("load eval JSONL {eval_path}: {e}")))?;
        let report = evaluate_detailed(&model, &cfg, &eval_seq, batch_size, seq_len, &device)?;
        println!(
            "{}",
            serde_json::to_string_pretty(&report).expect("serialize eval report")
        );
        return Ok(());
    }

    println!(
        "[config] scale={} chunk={chunk_id}/7 ({} CT-CEC layers, d_model={}, seq_len={seq_len}, grad_accum={grad_accum}, grad_clip={grad_clip:.2}, chunk_params={:.2}M, total_21b={:.2}B) preset={preset} bcd_sweep={bcd_sweep} max_lr={max_lr} steps={steps} resume_step={}",
        cfg.scale,
        cfg.n_layers,
        cfg.d_model,
        cfg.params_per_chunk() as f64 / 1e6,
        cfg.total_7_chunk_params() as f64 / 1e9,
        ckpt_state.step,
    );

    let (train_samples, eval_samples) = match data_path {
        Some(p) => {
            let mut loaded = load_jsonl_sequences(
                Path::new(p),
                &tokenizer,
                seq_len,
                cfg.vocab_size,
                cfg.n_decisions,
            )
            .map_err(|e| candle_core::Error::Msg(format!("load JSONL {p}: {e}")))?;
            let eval_n = if loaded.len() >= 4 {
                (loaded.len() / 10).max(1)
            } else {
                0
            };
            let eval = loaded.split_off(loaded.len() - eval_n);
            println!(
                "[OK] Loaded {} train + {} held-out eval sequences from {p}",
                loaded.len(),
                eval.len()
            );
            (loaded, eval)
        }
        None => (Vec::new(), Vec::new()),
    };

    let mut opt = AdamW::new(
        varmap.all_vars(),
        ParamsAdamW {
            lr: max_lr,
            ..Default::default()
        },
    )?;

    let dec_weight: f64 = args
        .iter()
        .position(|a| a == "--dec-weight")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| default_dec_weight(chunk_id));

    let total_target_steps = ckpt_state.step + steps;
    for local_step in 0..steps {
        let global_step = ckpt_state.step + local_step;
        let cur_lr = cosine_lr(
            global_step,
            warmup_steps,
            total_target_steps,
            max_lr,
            min_lr,
        );
        opt.set_learning_rate(cur_lr);

        let mut accum_total: Option<Tensor> = None;
        let mut last_lm = 0.0f32;
        let mut last_dec = 0.0f32;

        for micro in 0..grad_accum {
            let (input_ids, target_ids, target_dec) = if !train_samples.is_empty() {
                let batch = build_sequence_batch(
                    &train_samples,
                    ckpt_state.sample_cursor,
                    batch_size,
                    seq_len,
                    &device,
                )?;
                ckpt_state.sample_cursor += batch_size;
                batch
            } else {
                let x_vec: Vec<u32> = (0..batch_size * seq_len)
                    .map(|i| ((i + global_step + micro) % cfg.vocab_size) as u32)
                    .collect();
                let y_vec: Vec<u32> = (0..batch_size * seq_len)
                    .map(|i| ((i + global_step + micro + 1) % cfg.vocab_size) as u32)
                    .collect();
                let d_vec: Vec<u32> = (0..batch_size)
                    .map(|i| (i % cfg.n_decisions) as u32)
                    .collect();
                (
                    Tensor::from_vec(x_vec, (batch_size, seq_len), &device)?,
                    Tensor::from_vec(y_vec, (batch_size, seq_len), &device)?,
                    Tensor::from_vec(d_vec, batch_size, &device)?,
                )
            };

            let (total, lm_loss, dec_loss) = compute_dual_loss(
                &model,
                &input_ids,
                &target_ids,
                &target_dec,
                cfg.vocab_size,
                dec_weight,
            )?;
            last_lm = lm_loss.to_scalar::<f32>()?;
            last_dec = dec_loss.to_scalar::<f32>()?;
            let scaled = (&total / (grad_accum as f64))?;
            accum_total = Some(match accum_total {
                Some(prev) => (&prev + &scaled)?,
                None => scaled,
            });
            ckpt_state.tokens_seen += (batch_size * seq_len) as u64;
        }

        let step_loss = accum_total.expect("grad_accum >= 1");
        let loss_val = step_loss.to_scalar::<f32>()?;
        let mut grads = step_loss.backward()?;
        let grad_norm = clip_grad_norm(&varmap, &mut grads, grad_clip)?;
        opt.step(&grads)?;
        ckpt_state.last_train_loss = loss_val;

        if local_step == 0
            || local_step + 1 == steps
            || (steps >= 10 && local_step % (steps / 5) == 0)
        {
            println!(
                "[chunk {chunk_id}/7 | step {global_step}] device={:?} lr={cur_lr:.6} dec_w={dec_weight:.2} grad_norm={grad_norm:.3} lm_loss={last_lm:.4} dec_loss={last_dec:.4} tokens={}",
                device, ckpt_state.tokens_seen
            );
        }
    }
    ckpt_state.step = total_target_steps;

    if !eval_samples.is_empty() {
        let eval_loss =
            evaluate_holdout(&model, &cfg, &eval_samples, batch_size, seq_len, &device)?;
        let improved = ckpt_state
            .best_eval_loss
            .is_none_or(|best| eval_loss < best);
        if improved {
            ckpt_state.best_eval_loss = Some(eval_loss);
        }
        println!(
            "[eval] chunk={chunk_id}/7 held_out_loss={eval_loss:.4} best={:?}",
            ckpt_state.best_eval_loss
        );
    }

    let shard_path = out_dir.join(format!("model-{chunk_id:05}-of-00007.safetensors"));
    export_bf16_shard(&varmap, &shard_path)?;
    let shard_hash = sha256_file(&shard_path).ok();
    ckpt_state.shard_sha256 = shard_hash.clone();
    std::fs::write(
        &state_path,
        serde_json::to_vec_pretty(&ckpt_state).expect("serialize state"),
    )
    .expect("write state json");
    println!(
        "[OK] Exported pure 16-bit BF16 shard {chunk_id}/7 to {} (sha256={}..) + state {}",
        shard_path.display(),
        shard_hash
            .as_deref()
            .map(|h| &h[..16])
            .unwrap_or("unavailable"),
        state_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_3b_chunk_scale_math_totals_near_21b() {
        let cfg = MoiraCandleConfig::from_scale("3b-chunk", 1);
        let per_chunk = cfg.params_per_chunk();
        let total = cfg.total_7_chunk_params();
        assert!(
            per_chunk > 2_900_000_000 && per_chunk < 3_100_000_000,
            "expected ~3B per chunk, got {per_chunk}"
        );
        assert!(
            total > 20_500_000_000 && total < 21_500_000_000,
            "expected ~21B across 7 chunks, got {total}"
        );
    }

    #[test]
    fn test_cosine_lr_warmup_and_decay_bounds() {
        let lr0 = cosine_lr(0, 10, 100, 1e-3, 1e-4);
        let lr_peak = cosine_lr(9, 10, 100, 1e-3, 1e-4);
        let lr_end = cosine_lr(100, 10, 100, 1e-3, 1e-4);
        assert!((lr0 - 1e-4).abs() < 1e-9);
        assert!((lr_peak - 1e-3).abs() < 1e-9);
        assert!((lr_end - 1e-4).abs() < 1e-9);
    }

    #[test]
    fn test_sequence_tokenization_and_checkpoint_state_roundtrip() {
        let tok = MoiraBpeTokenizer::byte_only();
        let (inp, tgt) = tokenize_to_sequence("fn main() {}", &tok, 16, 256);
        assert_eq!(inp.len(), 16);
        assert_eq!(tgt.len(), 16);
        assert_eq!(inp[1], tgt[0]);

        let st = ChunkCheckpointState {
            chunk_id: 2,
            scale: "dev".into(),
            step: 42,
            sample_cursor: 168,
            tokens_seen: 86_016,
            last_train_loss: 2.15,
            best_eval_loss: Some(2.05),
            shard_sha256: Some(sha256_hex(b"moira-shard-2")),
        };
        let encoded = serde_json::to_string(&st).unwrap();
        let decoded: ChunkCheckpointState = serde_json::from_str(&encoded).unwrap();
        assert_eq!(st, decoded);
    }

    #[test]
    fn test_strict_causality_and_cross_token_mixing() {
        let device = Device::Cpu;
        let cfg = MoiraCandleConfig::from_scale("smoke", 1);
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let blk = MoiraCtCecBlock::new(&cfg, vb.pp("blk")).unwrap();

        // Sequence of length 5: mutate token 3 -> positions 0..=2 MUST stay bit-identical,
        // while position 4 MUST change (proving cross-token causal information flow!).
        let base_data: Vec<f32> = (0..5 * cfg.d_model)
            .map(|i| ((i % 17) as f32) * 0.05)
            .collect();
        let mut mut_future = base_data.clone();
        for d in 0..cfg.d_model {
            mut_future[3 * cfg.d_model + d] += 2.5;
        }
        let x1 = Tensor::from_vec(base_data, (1, 5, cfg.d_model), &device).unwrap();
        let x2 = Tensor::from_vec(mut_future, (1, 5, cfg.d_model), &device).unwrap();
        let y1 = blk.forward(&x1).unwrap().to_vec3::<f32>().unwrap();
        let y2 = blk.forward(&x2).unwrap().to_vec3::<f32>().unwrap();

        for t in 0..3 {
            let max_diff: f32 = y1[0][t]
                .iter()
                .zip(y2[0][t].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(
                max_diff < 1e-5,
                "Causal leak! Future token 3 affected past position {t} (diff={max_diff})"
            );
        }
        let future_diff: f32 = y1[0][4]
            .iter()
            .zip(y2[0][4].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            future_diff > 1e-4,
            "Cross-token mixing missing! Token 3 did not influence position 4 (diff={future_diff})"
        );
    }

    #[test]
    fn test_continuous_sequence_packing_eliminates_padding() {
        let tok = MoiraBpeTokenizer::byte_only();
        let docs = vec![
            ("alpha beta".to_string(), 0),
            ("gamma delta".to_string(), 1),
            ("epsilon zeta".to_string(), 2),
        ];
        let packed = pack_sequences(&docs, &tok, 12, 256, 3);
        assert!(packed.len() >= 2, "expected packed windows without padding");
        // Verify first window packs across document boundary (contains real non-zero tokens after EOS)
        let non_zero = packed[0].input_ids.iter().filter(|&&id| id != 0).count();
        assert!(
            non_zero >= 10,
            "packed window should be dense with real tokens"
        );
    }

    #[test]
    fn test_chunk_aware_decision_weight_and_hf_index_shared_weights() {
        assert_eq!(default_dec_weight(1), 0.0);
        assert_eq!(default_dec_weight(2), 0.0);
        assert_eq!(default_dec_weight(4), 1.0);
        assert_eq!(default_dec_weight(7), 0.25);

        let cfg = MoiraCandleConfig::from_scale("smoke", 1);
        let dir = std::env::temp_dir().join("moira_test_hf_index_shared");
        write_7x3b_hf_index(&dir, &cfg).unwrap();
        let raw = std::fs::read_to_string(dir.join("model.safetensors.index.json")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(raw.contains("shared.tok_emb.weight"));
        assert!(raw.contains("shared.final_norm.weight"));
        assert!(raw.contains("shared.lm_head.weight"));
        assert!(raw.contains("shared.decision_head.weight"));
        assert!(raw.contains("chunks.7.w_res_out.weight"));
    }

    #[test]
    fn test_sha256_matches_standard_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn test_global_grad_norm_clipping_caps_large_gradients() {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let w = vb
            .get_with_hints((4,), "w", candle_nn::Init::Const(2.0))
            .unwrap();
        // Force a large gradient: loss = sum(100 * w^2) -> grad = 200 * w
        let loss = (w.sqr().unwrap() * 100.0).unwrap().sum_all().unwrap();
        let mut grads = loss.backward().unwrap();
        let pre_norm = clip_grad_norm(&varmap, &mut grads, 1.0).unwrap();
        assert!(
            pre_norm > 1.0,
            "expected pre-clip norm > 1.0, got {pre_norm}"
        );
        let post_norm = clip_grad_norm(&varmap, &mut grads, 0.0).unwrap();
        assert!(
            post_norm <= 1.0 + 1e-4,
            "expected post-clip norm <= 1.0, got {post_norm}"
        );
    }

    #[test]
    fn test_autoregressive_generate_and_guardrail_toggle() {
        let device = Device::Cpu;
        let cfg = MoiraCandleConfig::from_scale("smoke", 4);
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model = MoiraCandleDualHead::new(&cfg, vb).unwrap();
        let tok = MoiraBpeTokenizer::byte_only();

        let r1 = generate_text(
            &model,
            &cfg,
            &tok,
            "solve 2+2",
            8,
            0.7,
            0.9,
            123,
            true,
            &device,
        )
        .unwrap();
        let r2 = generate_text(
            &model,
            &cfg,
            &tok,
            "solve 2+2",
            8,
            0.7,
            0.9,
            123,
            true,
            &device,
        )
        .unwrap();
        assert_eq!(
            r1.generated_text, r2.generated_text,
            "deterministic seed should reproduce identical output"
        );
        let prob_sum: f32 = r1.decision_probs.iter().sum();
        assert!((prob_sum - 1.0).abs() < 1e-4);

        let r_off = generate_text(
            &model,
            &cfg,
            &tok,
            "solve 2+2",
            8,
            0.7,
            0.9,
            123,
            false,
            &device,
        )
        .unwrap();
        assert!(!r_off.guardrail_enabled);
        assert_eq!(r_off.guardrail_action, "bypassed");
    }

    #[test]
    fn test_cli_merge_dir_and_out_dir_resolution() {
        let args: Vec<String> = vec![
            "--merge-7x3b".into(),
            "--out-dir".into(),
            "/tmp/moira_custom".into(),
        ];
        assert_eq!(resolve_out_dir(&args), "/tmp/moira_custom");
        assert_eq!(resolve_merge_dir(&args, 0), "/tmp/moira_custom");

        let args_pos: Vec<String> = vec!["--merge-7x3b".into(), "/tmp/direct_dir".into()];
        assert_eq!(resolve_merge_dir(&args_pos, 0), "/tmp/direct_dir");
    }
}
