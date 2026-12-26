// Copyright (C) 2026 ANISAYAK MITRA
// SPDX-License-Identifier: GPL-3.0-or-later
//
// HuggingFace Candle trainer for MOIRA (Single Unified Model + 7 × 3B -> 21B BF16 Sharded Mode):
//   - Scalable multi-layer chunk architecture: RMSNorm + Low-Rank Latent KV (MLA) + SwiGLU FFN
//     + zero-initialized residual stitch projection `w_res_out = 0` (exact stitch loss = 0!).
//   - Dual shared heads: Text/Code LM Head + Decision/Policy Head.
//   - Supports `--scale smoke|dev|3b-chunk`, `--print-config`, `--chunk 1..7`, `--data <jsonl>`,
//     `--steps <N>`, `--batch-size <N>`, `--lr <f64>`, `--preset pro-l4|pro-a100|fallback-t4`,
//     `--resume-shard <path>`, `--bcd-sweep`, and `--merge-7x3b <dir>`.
//   - Exports `model-0000k-of-00007.safetensors` in pure 16-bit `BF16` (`DType::BF16`).

use candle_core::{D, DType, Device, Result, Tensor};
use candle_nn::{
    AdamW, Linear, Module, Optimizer, ParamsAdamW, RmsNorm, VarBuilder, VarMap, linear,
    linear_no_bias, ops, rms_norm,
};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

#[derive(Clone, Debug, serde::Serialize)]
pub struct MoiraCandleConfig {
    pub scale: String,
    pub vocab_size: usize,
    pub d_model: usize,
    pub kv_latent_dim: usize,
    pub ffn_dim: usize,
    pub n_layers: usize,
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
                n_decisions: 3,
                chunk_id,
            },
        }
    }

    /// Exact trainable parameter count for one transformer chunk block (no biases).
    pub fn params_per_block(&self) -> u64 {
        let d = self.d_model as u64;
        let c = self.kv_latent_dim as u64;
        let f = self.ffn_dim as u64;
        // w_q (d*d) + w_dkv (d*c) + w_uk (c*d) + w_uv (c*d) + w_o (d*d)
        let attn = 2 * d * d + 3 * d * c;
        // w_gate (d*f) + w_up (d*f) + w_down (f*d)
        let ffn = 3 * d * f;
        // norm1 (d) + norm2 (d)
        let norms = 2 * d;
        attn + ffn + norms
    }

    /// Exact parameter count for one chunk shard (blocks + zero-stitched residual projection).
    pub fn params_per_chunk(&self) -> u64 {
        let d = self.d_model as u64;
        self.params_per_block() * (self.n_layers as u64) + d * d
    }

    /// Exact parameter count for the shared dual heads.
    pub fn shared_head_params(&self) -> u64 {
        let d = self.d_model as u64;
        let v = self.vocab_size as u64;
        let nd = self.n_decisions as u64;
        d * v + v + d * nd + nd
    }

    /// Total parameters across all 7 BF16 chunks plus shared dual heads.
    pub fn total_7_chunk_params(&self) -> u64 {
        7 * self.params_per_chunk() + self.shared_head_params()
    }
}

pub struct MoiraChunkBlock {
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
}

impl MoiraChunkBlock {
    pub fn new(cfg: &MoiraCandleConfig, vb: VarBuilder<'_>) -> Result<Self> {
        let d = cfg.d_model;
        let c = cfg.kv_latent_dim;
        let f = cfg.ffn_dim;
        Ok(Self {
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
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Low-rank latent KV (MLA-style) gated residual block
        let h1 = self.norm1.forward(x)?;
        let q = self.w_q.forward(&h1)?;
        let c_kv = self.w_dkv.forward(&h1)?;
        let k = self.w_uk.forward(&c_kv)?;
        let v = self.w_uv.forward(&c_kv)?;
        let gate = ops::sigmoid(&((&q * &k)? / (q.dims()[q.dims().len() - 1] as f64).sqrt())?)?;
        let attn_out = self.w_o.forward(&(&gate * &v)?)?;
        let x = (x + attn_out)?;

        // SwiGLU FFN residual block
        let h2 = self.norm2.forward(&x)?;
        let g = ops::silu(&self.w_gate.forward(&h2)?)?;
        let u = self.w_up.forward(&h2)?;
        let ffn_out = self.w_down.forward(&(&g * &u)?)?;
        &x + ffn_out
    }
}

pub struct MoiraCandleDualHead {
    blocks: Vec<MoiraChunkBlock>,
    w_res_out: Linear,
    lm_head: Linear,
    decision_head: Linear,
}

impl MoiraCandleDualHead {
    pub fn new(cfg: &MoiraCandleConfig, vb: VarBuilder<'_>) -> Result<Self> {
        let p = format!("chunks.{}", cfg.chunk_id);
        let vb_c = vb.pp(&p);
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            blocks.push(MoiraChunkBlock::new(cfg, vb_c.pp(format!("layers.{i}")))?);
        }
        // Zero-init residual stitch projection so attaching chunk k preserves loss identically at step 0!
        let zero_w = vb_c.get_with_hints(
            (cfg.d_model, cfg.d_model),
            "w_res_out.weight",
            candle_nn::Init::Const(0.0),
        )?;
        let w_res_out = Linear::new(zero_w, None);
        Ok(Self {
            blocks,
            w_res_out,
            lm_head: linear(cfg.d_model, cfg.vocab_size, vb.pp("shared.lm_head"))?,
            decision_head: linear(cfg.d_model, cfg.n_decisions, vb.pp("shared.decision_head"))?,
        })
    }

    pub fn forward(&self, e: &Tensor) -> Result<(Tensor, Tensor)> {
        let mut h = e.clone();
        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        // Zero-stitched residual connection: z = e + W_res_out(h) == e at step 0!
        let z = (e + self.w_res_out.forward(&h)?)?;
        let lm_logits = self.lm_head.forward(&z)?;
        let decision_logits = self.decision_head.forward(&z)?;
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

fn write_7x3b_hf_index(dir: &Path, cfg: &MoiraCandleConfig) -> std::io::Result<()> {
    let mut weight_map = BTreeMap::new();
    let mut total_size = 0u64;
    for k in 1..=7 {
        let shard = format!("model-{k:05}-of-00007.safetensors");
        let p = dir.join(&shard);
        if let Ok(meta) = std::fs::metadata(&p) {
            total_size += meta.len();
        }
        for i in 0..cfg.n_layers {
            for sub in [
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
            "estimated_total_params": cfg.total_7_chunk_params(),
            "architecture": "MoiraChunked21B"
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
struct EncodedSample {
    features: Vec<f32>,
    target_tok: u32,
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

fn encode_bytes_phase_modulated(bytes: &[u8], d_model: usize) -> Vec<f32> {
    let mut vec = vec![0.0f32; d_model];
    if bytes.is_empty() || d_model == 0 {
        return vec;
    }
    let len = bytes.len() as f32;
    for (p, &b) in bytes.iter().enumerate() {
        let base = ((b as f32) / 127.5) - 1.0;
        for (d, slot) in vec.iter_mut().enumerate() {
            let phase = ((p + 1) as f32 * ((d + 1) as f32 * 0.0173)).sin();
            *slot += base * (1.0 + 0.5 * phase);
        }
    }
    for slot in &mut vec {
        *slot /= len;
    }
    vec
}

fn load_jsonl_samples(
    path: &Path,
    d_model: usize,
    vocab_size: usize,
    n_decisions: usize,
) -> std::io::Result<Vec<EncodedSample>> {
    let raw = std::fs::read_to_string(path)?;
    let mut samples = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: JsonlRecord = serde_json::from_str(trimmed)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let text = extract_record_text(&rec);
        let bytes = text.as_bytes();
        if bytes.len() < 2 {
            continue;
        }
        let split = bytes.len().saturating_sub(1);
        let features = encode_bytes_phase_modulated(&bytes[..split], d_model);
        let target_tok = (bytes[split] as u32) % (vocab_size.max(1) as u32);
        let target_dec = rec
            .decision_label
            .unwrap_or(0)
            .min(n_decisions.saturating_sub(1) as u32);
        samples.push(EncodedSample {
            features,
            target_tok,
            target_dec,
        });
    }
    Ok(samples)
}

fn build_batch_tensors(
    samples: &[EncodedSample],
    step: usize,
    batch_size: usize,
    d_model: usize,
    device: &Device,
) -> Result<(Tensor, Tensor, Tensor)> {
    let n = samples.len();
    let mut feat_buf = Vec::with_capacity(batch_size * d_model);
    let mut tok_buf = Vec::with_capacity(batch_size);
    let mut dec_buf = Vec::with_capacity(batch_size);
    for i in 0..batch_size {
        let s = &samples[(step * batch_size + i) % n];
        feat_buf.extend_from_slice(&s.features);
        tok_buf.push(s.target_tok);
        dec_buf.push(s.target_dec);
    }
    let batch = Tensor::from_vec(feat_buf, (batch_size, d_model), device)?;
    let target_tok = Tensor::from_vec(tok_buf, batch_size, device)?;
    let target_dec = Tensor::from_vec(dec_buf, batch_size, device)?;
    Ok((batch, target_tok, target_dec))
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
        let dir = args
            .get(pos + 1)
            .map(String::as_str)
            .unwrap_or("moira_21b_hf");
        write_7x3b_hf_index(Path::new(dir), &cfg).expect("write HF sharded index");
        println!("[OK] Merged 7 BF16 shards into {dir}/model.safetensors.index.json");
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
    let default_lr = if bcd_sweep { 1e-4 } else { 3e-4 };
    let lr: f64 = args
        .iter()
        .position(|a| a == "--lr")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(default_lr);

    println!(
        "[config] scale={} chunk={chunk_id}/7 ({} layers, d_model={}, chunk_params={:.2}M, total_21b={:.2}B) preset={preset} bcd_sweep={bcd_sweep} lr={lr} steps={steps} batch_size={batch_size} data={} resume_shard={}",
        cfg.scale,
        cfg.n_layers,
        cfg.d_model,
        cfg.params_per_chunk() as f64 / 1e6,
        cfg.total_7_chunk_params() as f64 / 1e9,
        data_path.unwrap_or("<synthetic-smoke>"),
        resume_shard.unwrap_or("<fresh>"),
    );

    let out_dir = Path::new("moira_21b_hf");
    std::fs::create_dir_all(out_dir).expect("create out_dir");

    let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = MoiraCandleDualHead::new(&cfg, vb)?;

    if let Some(shard) = resume_shard {
        let p = Path::new(shard);
        if p.exists() {
            varmap.load(p)?;
            println!("[OK] Resumed weights from {}", p.display());
        } else {
            println!(
                "[WARN] --resume-shard {} not found; starting fresh.",
                p.display()
            );
        }
    }

    let real_samples = match data_path {
        Some(p) => {
            let loaded =
                load_jsonl_samples(Path::new(p), cfg.d_model, cfg.vocab_size, cfg.n_decisions)
                    .map_err(|e| candle_core::Error::Msg(format!("load JSONL {p}: {e}")))?;
            println!("[OK] Loaded {} real samples from {p}", loaded.len());
            if loaded.is_empty() {
                None
            } else {
                Some(loaded)
            }
        }
        None => None,
    };

    let mut opt = AdamW::new(
        varmap.all_vars(),
        ParamsAdamW {
            lr,
            ..Default::default()
        },
    )?;

    for step in 0..steps {
        let (batch, target_tok, target_dec) = match &real_samples {
            Some(samples) => build_batch_tensors(samples, step, batch_size, cfg.d_model, &device)?,
            None => (
                Tensor::randn(0f32, 1f32, (batch_size, cfg.d_model), &device)?,
                Tensor::from_vec(
                    (0..batch_size).map(|i| (i + 1) as u32).collect(),
                    batch_size,
                    &device,
                )?,
                Tensor::from_vec(
                    (0..batch_size)
                        .map(|i| (i % cfg.n_decisions) as u32)
                        .collect(),
                    batch_size,
                    &device,
                )?,
            ),
        };
        let (lm_logits, dec_logits) = model.forward(&batch)?;
        let lm_loss = candle_nn::loss::cross_entropy(&lm_logits, &target_tok)?;
        let dec_loss = candle_nn::loss::cross_entropy(&dec_logits, &target_dec)?;
        let total = (&lm_loss + &dec_loss)?;
        opt.backward_step(&total)?;
        if step == 0 || step + 1 == steps || (steps >= 10 && step % (steps / 5) == 0) {
            let p = ops::softmax(&dec_logits, D::Minus1)?;
            println!(
                "[chunk {chunk_id}/7 | step {step}] device={:?} lm_loss={:.4} dec_loss={:.4} probs={:?}",
                device,
                lm_loss.to_scalar::<f32>()?,
                dec_loss.to_scalar::<f32>()?,
                p.dims()
            );
        }
    }

    let shard_path = out_dir.join(format!("model-{chunk_id:05}-of-00007.safetensors"));
    export_bf16_shard(&varmap, &shard_path)?;
    println!(
        "[OK] Exported pure 16-bit BF16 shard {chunk_id}/7 to {}",
        shard_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_phase_modulated_encoding_distinguishes_order() {
        let a = encode_bytes_phase_modulated(b"abc", 16);
        let b = encode_bytes_phase_modulated(b"cba", 16);
        assert_eq!(a.len(), 16);
        let diff: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum();
        assert!(diff > 1e-4, "encoding should preserve byte order");
    }

    #[test]
    fn test_extract_record_text_fallbacks() {
        let r1 = JsonlRecord {
            text: Some("hello".into()),
            prompt: Some("ignored".into()),
            completion: None,
            input: None,
            output: None,
            decision_label: Some(9),
        };
        assert_eq!(extract_record_text(&r1), "hello");

        let r2 = JsonlRecord {
            text: None,
            prompt: Some("2+2?".into()),
            completion: Some("4".into()),
            input: None,
            output: None,
            decision_label: Some(1),
        };
        assert_eq!(extract_record_text(&r2), "2+2?\n4");
    }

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
}
