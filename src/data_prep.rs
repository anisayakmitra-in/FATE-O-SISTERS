// Copyright (C) 2026 ANISAYAK MITRA
// SPDX-License-Identifier: GPL-3.0-or-later
//
// 100% Pure Rust Dataset Prep for MOIRA (7 x 3B -> 21B BF16 Chunks).
// Zero Python dependencies: reads `configs/chunks-7x3b.toml` & `configs/m1-sources.toml`,
// supports `--list`, `--demo`, and streaming rows via the Hugging Face Datasets Server API.

#![forbid(unsafe_code)]

use crate::pnn::Sha256;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Debug)]
pub struct ChunkManifestEntry {
    pub chunk_id: usize,
    pub domain: String,
    pub shard_file: String,
    pub role: String,
    pub loss_type: String,
    pub sources: Vec<String>,
    pub eval_holdouts: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct SourceCatalogEntry {
    pub source_id: String,
    pub kind: String,
    pub uri: String,
    pub license: String,
    pub config: String,
    pub split: String,
    pub license_verified: bool,
}

fn unquote(val: &str) -> String {
    let v = val.trim();
    if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
        v[1..v.len() - 1].to_string()
    } else {
        v.to_string()
    }
}

fn parse_string_array(val: &str) -> Vec<String> {
    let trimmed = val.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or("");
    inner
        .split(',')
        .map(unquote)
        .filter(|s| !s.is_empty())
        .collect()
}

pub fn load_chunks_manifest(path: &Path) -> std::io::Result<BTreeMap<usize, ChunkManifestEntry>> {
    let raw = fs::read_to_string(path)?;
    let mut map = BTreeMap::new();
    let mut current: Option<ChunkManifestEntry> = None;

    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if t == "[[chunks]]" {
            if let Some(entry) = current.take() {
                map.insert(entry.chunk_id, entry);
            }
            current = Some(ChunkManifestEntry {
                chunk_id: 0,
                domain: String::new(),
                shard_file: String::new(),
                role: String::new(),
                loss_type: String::new(),
                sources: Vec::new(),
                eval_holdouts: Vec::new(),
            });
            continue;
        }
        if let (Some(entry), Some((k, v))) = (current.as_mut(), t.split_once('=')) {
            match k.trim() {
                "chunk_id" => entry.chunk_id = v.trim().parse().unwrap_or(0),
                "domain" => entry.domain = unquote(v),
                "shard_file" => entry.shard_file = unquote(v),
                "role" => entry.role = unquote(v),
                "loss_type" => entry.loss_type = unquote(v),
                "sources" => entry.sources = parse_string_array(v),
                "eval_holdouts" => entry.eval_holdouts = parse_string_array(v),
                _ => {}
            }
        }
    }
    if let Some(entry) = current {
        map.insert(entry.chunk_id, entry);
    }
    Ok(map)
}

pub fn load_source_catalog(path: &Path) -> std::io::Result<BTreeMap<String, SourceCatalogEntry>> {
    let raw = fs::read_to_string(path)?;
    let mut map = BTreeMap::new();
    let mut current: Option<SourceCatalogEntry> = None;

    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if t == "[[sources]]" {
            if let Some(entry) = current.take()
                && !entry.source_id.is_empty()
            {
                map.insert(entry.source_id.clone(), entry);
            }
            current = Some(SourceCatalogEntry {
                source_id: String::new(),
                kind: String::new(),
                uri: String::new(),
                license: String::new(),
                config: "default".to_string(),
                split: "train".to_string(),
                license_verified: false,
            });
            continue;
        }
        if let (Some(entry), Some((k, v))) = (current.as_mut(), t.split_once('=')) {
            match k.trim() {
                "source_id" => entry.source_id = unquote(v),
                "kind" => entry.kind = unquote(v),
                "uri" => entry.uri = unquote(v),
                "license" => entry.license = unquote(v),
                "config" => entry.config = unquote(v),
                "split" => entry.split = unquote(v),
                "license_verified" => entry.license_verified = v.trim() == "true",
                _ => {}
            }
        }
    }
    if let Some(entry) = current
        && !entry.source_id.is_empty()
    {
        map.insert(entry.source_id.clone(), entry);
    }
    Ok(map)
}

fn sha256_prefix16(text: &str) -> String {
    let mut h = Sha256::new();
    h.update(text.as_bytes());
    h.finalize_hex().chars().take(16).collect()
}

pub fn normalize_row_json(row: &Value, source_id: &str, chunk_id: usize) -> Option<Value> {
    let text_keys = [
        "text",
        "content",
        "problem",
        "question",
        "instruction",
        "prompt",
    ];
    let answer_keys = [
        "generated_solution",
        "solution",
        "answer",
        "response",
        "completion",
        "output",
    ];
    let prompt = text_keys
        .iter()
        .find_map(|k| row.get(*k).and_then(Value::as_str))
        .map(str::trim)
        .unwrap_or("");
    let answer = answer_keys
        .iter()
        .find_map(|k| row.get(*k).and_then(Value::as_str))
        .map(str::trim)
        .unwrap_or("");
    if prompt.is_empty() && answer.is_empty() {
        return None;
    }
    let text = if chunk_id == 4 {
        json!({
            "phase": "plan_tool_verify_finish",
            "effort": "high",
            "goal": prompt,
            "action": answer,
            "verify_before_commit": true,
        })
        .to_string()
    } else if !prompt.is_empty() && !answer.is_empty() {
        format!("{prompt}\n{answer}")
    } else if !prompt.is_empty() {
        prompt.to_string()
    } else {
        answer.to_string()
    };

    Some(json!({
        "source_id": source_id,
        "chunk_id": chunk_id,
        "text": text,
        "decision_label": if chunk_id == 4 { 1 } else { 0 },
        "sha256_prefix": sha256_prefix16(&text),
    }))
}

pub fn write_demo_jsonl(
    chunk: &ChunkManifestEntry,
    out_path: &Path,
    count: usize,
) -> std::io::Result<usize> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut f = File::create(out_path)?;
    for i in 0..count {
        let row = json!({
            "prompt": format!("[DEMO {} #{}] input_step={}", chunk.domain, i, i),
            "answer": format!("verified_target={}", i * 3 + chunk.chunk_id),
        });
        let mut rec = normalize_row_json(&row, "local-demo-fixture", chunk.chunk_id)
            .expect("demo row always normalizes");
        if let Some(obj) = rec.as_object_mut() {
            obj.insert("decision_label".into(), json!(i % 3));
        }
        writeln!(f, "{rec}")?;
    }
    Ok(count)
}

fn fetch_hf_rows_via_curl(
    dataset: &str,
    config: &str,
    split: &str,
    offset: usize,
    length: usize,
) -> Result<Vec<Value>, String> {
    let url = format!(
        "https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
    );
    let mut cmd = Command::new("curl");
    cmd.args(["-sSfL", &url]);
    if let Ok(token) = std::env::var("HF_TOKEN")
        && !token.is_empty()
    {
        cmd.args(["-H", &format!("Authorization: Bearer {token}")]);
    }
    let output = cmd
        .output()
        .map_err(|e| format!("curl spawn failed: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "HTTP fetch failed for {dataset}: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let parsed: Value =
        serde_json::from_slice(&output.stdout).map_err(|e| format!("invalid JSON: {e}"))?;
    let rows = parsed
        .get("rows")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    Ok(rows
        .into_iter()
        .filter_map(|item| item.get("row").cloned())
        .collect())
}

pub fn run_prepare_data_cli(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let chunk_id: usize = args
        .iter()
        .position(|a| a == "--chunk")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .clamp(1, 7);
    let list_only = args.iter().any(|a| a == "--list");
    let demo_mode = args.iter().any(|a| a == "--demo");
    let max_rows: usize = args
        .iter()
        .position(|a| a == "--max-rows")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(100);
    let out_path: PathBuf = args
        .iter()
        .position(|a| a == "--out")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(format!("data/chunk_{chunk_id}.jsonl")));

    let chunks = load_chunks_manifest(Path::new("configs/chunks-7x3b.toml"))?;
    let sources = load_source_catalog(Path::new("configs/m1-sources.toml"))?;
    let chunk = chunks
        .get(&chunk_id)
        .ok_or_else(|| format!("chunk {chunk_id} not found in configs/chunks-7x3b.toml"))?;

    if list_only {
        println!("Chunk {chunk_id}/7: {}", chunk.domain);
        println!("  Role        : {}", chunk.role);
        println!("  Shard       : {}", chunk.shard_file);
        println!("  Loss        : {}", chunk.loss_type);
        println!("  Sources     :");
        for sid in &chunk.sources {
            if let Some(s) = sources.get(sid) {
                println!(
                    "    - {} ({}, verified={})",
                    sid, s.license, s.license_verified
                );
            }
        }
        if !chunk.eval_holdouts.is_empty() {
            println!("  Eval holdout: {}", chunk.eval_holdouts.join(", "));
        }
        return Ok(());
    }

    if demo_mode {
        let count = max_rows.clamp(4, 64);
        write_demo_jsonl(chunk, &out_path, count)?;
        println!(
            "[OK] Wrote {count} pure-Rust demo JSONL rows for chunk {chunk_id}/7 ({}) to {}",
            chunk.domain,
            out_path.display()
        );
        return Ok(());
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut f = File::create(&out_path)?;
    let hf_sources: Vec<&SourceCatalogEntry> = chunk
        .sources
        .iter()
        .filter_map(|sid| sources.get(sid))
        .filter(|s| s.kind == "hf-dataset")
        .collect();
    if hf_sources.is_empty() {
        return Err(format!("No hf-dataset sources for chunk {chunk_id}").into());
    }
    let per_source = (max_rows / hf_sources.len()).max(1);
    let mut written = 0usize;

    for src in hf_sources {
        let ds_name = src.uri.strip_prefix("hf://datasets/").unwrap_or(&src.uri);
        let mut offset = 0usize;
        let mut src_count = 0usize;
        while src_count < per_source && written < max_rows {
            let page_len = (per_source - src_count).min(100);
            match fetch_hf_rows_via_curl(ds_name, &src.config, &src.split, offset, page_len) {
                Ok(rows) if !rows.is_empty() => {
                    for row in rows {
                        if let Some(rec) = normalize_row_json(&row, &src.source_id, chunk_id) {
                            writeln!(f, "{rec}")?;
                            src_count += 1;
                            written += 1;
                            if src_count >= per_source || written >= max_rows {
                                break;
                            }
                        }
                    }
                    offset += page_len;
                }
                Ok(_) => break,
                Err(e) => {
                    eprintln!("[WARN] Skipping {} ({e})", src.source_id);
                    break;
                }
            }
        }
        println!("[OK] {}: wrote {src_count} rows", src.source_id);
    }
    println!(
        "[DONE] Pure-Rust prep wrote {written} normalized rows to {}",
        out_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pure_rust_manifest_parser_loads_all_7_chunks() {
        let chunks = load_chunks_manifest(Path::new("configs/chunks-7x3b.toml"))
            .expect("load chunks-7x3b.toml");
        let sources = load_source_catalog(Path::new("configs/m1-sources.toml"))
            .expect("load m1-sources.toml");
        assert_eq!(chunks.len(), 7);
        for (id, ch) in &chunks {
            assert!(!ch.sources.is_empty(), "chunk {id} has no sources");
            for sid in &ch.sources {
                assert!(
                    sources.contains_key(sid),
                    "missing source_id {sid} in configs/m1-sources.toml"
                );
            }
        }
    }

    #[test]
    fn test_chunk4_normalization_emits_standalone_agent_trajectory() {
        let row = json!({"prompt": "Check Cargo.toml", "answer": "fs_read"});
        let rec = normalize_row_json(&row, "test-src", 4).expect("valid record");
        let text = rec["text"].as_str().expect("text field");
        assert!(text.contains("plan_tool_verify_finish"));
        assert_eq!(rec["decision_label"].as_u64(), Some(1));
    }
}
