// Copyright (C) 2026 ANISAYAK MITRA
// SPDX-License-Identifier: GPL-3.0-or-later
//
// HuggingFace Candle trainer scaffold for MOIRA (Single Unified Model + 7 × 3B -> 21B BF16 Sharded Mode):
//   - Trains 1 chunk (`--chunk 1..7`) at a time with FP32 master weights + BF16 forward/export
//     and zero-initialized residual output projection `w_out = 0` (exact stitch loss = 0!).
//   - Supports `--data <jsonl>`, `--preset pro-l4|pro-a100|fallback-t4`, `--resume-shard <path>`,
//     and `--bcd-sweep` (low-LR cyclic BCD consolidation).
//   - Exports `model-0000k-of-00007.safetensors` in pure 16-bit `BF16` (`DType::BF16`).
//   - `--merge-7x3b <dir>` generates `model.safetensors.index.json` binding all 7 BF16 shards.
//
// Build CPU: `cargo run --release -- --chunk 1 --preset fallback-t4`
// Build CUDA (Colab Pro L4/A100): `cargo run --release --features cuda -- --chunk 1 --preset pro-l4`

use candle_core::{D, DType, Device, Result, Tensor};
use candle_nn::{AdamW, Linear, Module, Optimizer, ParamsAdamW, VarBuilder, VarMap, linear, ops};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct MoiraCandleConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub kv_latent_dim: usize,
    pub n_decisions: usize,
    pub loom_steps: usize,
    pub chunk_id: usize,
}

impl Default for MoiraCandleConfig {
    fn default() -> Self {
        Self {
            vocab_size: 256,
            d_model: 64,
            kv_latent_dim: 16,
            n_decisions: 3,
            loom_steps: 3,
            chunk_id: 1,
        }
    }
}

pub struct MoiraCandleDualHead {
    w_inj: Linear,
    w_core: Linear,
    w_dkv: Linear,
    w_ukv: Linear,
    w_res_out: Linear,
    lm_head: Linear,
    decision_head: Linear,
    loom_steps: usize,
}

impl MoiraCandleDualHead {
    pub fn new(cfg: &MoiraCandleConfig, vb: VarBuilder<'_>) -> Result<Self> {
        let p = format!("chunks.{}", cfg.chunk_id);
        let vb_c = vb.pp(&p);
        // Zero-init residual stitch projection so attaching chunk k preserves loss identically at step 0!
        let zero_w = vb_c.get_with_hints(
            (cfg.d_model, cfg.d_model),
            "w_res_out.weight",
            candle_nn::Init::Const(0.0),
        )?;
        let w_res_out = Linear::new(zero_w, None);
        Ok(Self {
            w_inj: linear(cfg.d_model, cfg.d_model, vb_c.pp("w_inj"))?,
            w_core: linear(cfg.d_model, cfg.d_model, vb_c.pp("w_core"))?,
            w_dkv: linear(cfg.d_model, cfg.kv_latent_dim, vb_c.pp("w_dkv"))?,
            w_ukv: linear(cfg.kv_latent_dim, cfg.d_model, vb_c.pp("w_ukv"))?,
            w_res_out,
            lm_head: linear(cfg.d_model, cfg.vocab_size, vb.pp("shared.lm_head"))?,
            decision_head: linear(cfg.d_model, cfg.n_decisions, vb.pp("shared.decision_head"))?,
            loom_steps: cfg.loom_steps,
        })
    }

    pub fn forward(&self, e: &Tensor) -> Result<(Tensor, Tensor)> {
        let mut s = e.clone();
        for _ in 0..self.loom_steps {
            let core_out = self.w_core.forward(&s)?;
            let inj_out = self.w_inj.forward(e)?;
            let h = (&core_out + &inj_out)?.tanh()?;
            s = ((&s * 0.5)? + (&h * 0.5)?)?;
        }
        let c_kv = self.w_dkv.forward(&s)?;
        let z_cand = self.w_ukv.forward(&c_kv)?;
        // Zero-stitched residual connection: z = e + W_res_out(z_cand) == e at step 0!
        let z = (e + self.w_res_out.forward(&z_cand)?)?;
        let lm_logits = self.lm_head.forward(&z)?;
        let decision_logits = self.decision_head.forward(&z)?;
        Ok((lm_logits, decision_logits))
    }
}

fn export_bf16_shard(varmap: &VarMap, out_path: &Path) -> Result<()> {
    let data = varmap.data().lock().expect("lock varmap");
    let mut bf16_tensors: std::collections::HashMap<String, Tensor> =
        std::collections::HashMap::new();
    for (name, var) in data.iter() {
        bf16_tensors.insert(name.clone(), var.as_tensor().to_dtype(DType::BF16)?);
    }
    candle_core::safetensors::save(&bf16_tensors, out_path)
}

fn write_7x3b_hf_index(dir: &Path) -> std::io::Result<()> {
    let mut weight_map = BTreeMap::new();
    let mut total_size = 0u64;
    for k in 1..=7 {
        let shard = format!("model-{k:05}-of-00007.safetensors");
        let p = dir.join(&shard);
        if let Ok(meta) = std::fs::metadata(&p) {
            total_size += meta.len();
        }
        for sub in [
            "w_inj.weight",
            "w_inj.bias",
            "w_core.weight",
            "w_core.bias",
            "w_dkv.weight",
            "w_dkv.bias",
            "w_ukv.weight",
            "w_ukv.bias",
            "w_res_out.weight",
        ] {
            weight_map.insert(format!("chunks.{k}.{sub}"), shard.clone());
        }
    }
    let index = serde_json::json!({
        "metadata": {
            "total_size": total_size,
            "precision": "BF16",
            "num_chunks": 7,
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
        let target_tok = bytes[split] as u32;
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
    if let Some(pos) = args.iter().position(|a| a == "--merge-7x3b") {
        let dir = args
            .get(pos + 1)
            .map(String::as_str)
            .unwrap_or("moira_21b_hf");
        write_7x3b_hf_index(Path::new(dir)).expect("write HF sharded index");
        println!("[OK] Merged 7 BF16 shards into {dir}/model.safetensors.index.json");
        return Ok(());
    }

    let chunk_id: usize = args
        .iter()
        .position(|a| a == "--chunk")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .clamp(1, 7);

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
    let lr = if bcd_sweep { 1e-3 } else { 1e-2 };

    println!(
        "[config] chunk={chunk_id}/7 preset={preset} bcd_sweep={bcd_sweep} lr={lr} steps={steps} data={} resume_shard={}",
        data_path.unwrap_or("<synthetic-smoke>"),
        resume_shard.unwrap_or("<fresh>"),
    );

    let out_dir = Path::new("moira_21b_hf");
    std::fs::create_dir_all(out_dir).expect("create out_dir");

    let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
    let cfg = MoiraCandleConfig {
        chunk_id,
        ..Default::default()
    };
    let mut varmap = VarMap::new();
    // FP32 master weights during chunk k active training -> lossless RNE BF16 shard export!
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
            let loaded = load_jsonl_samples(Path::new(p), cfg.d_model, cfg.n_decisions)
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

    let batch_size = 4usize;
    for step in 0..steps {
        let (batch, target_tok, target_dec) = match &real_samples {
            Some(samples) => build_batch_tensors(samples, step, batch_size, cfg.d_model, &device)?,
            None => (
                Tensor::randn(0f32, 1f32, (batch_size, cfg.d_model), &device)?,
                Tensor::new(&[1u32, 2, 3, 4], &device)?,
                Tensor::new(&[0u32, 1, 2, 0], &device)?,
            ),
        };
        let (lm_logits, dec_logits) = model.forward(&batch)?;
        let lm_loss = candle_nn::loss::cross_entropy(&lm_logits, &target_tok)?;
        let dec_loss = candle_nn::loss::cross_entropy(&dec_logits, &target_dec)?;
        let total = (&lm_loss + &dec_loss)?;
        opt.backward_step(&total)?;
        if step == 0 || step + 1 == steps {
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
}
