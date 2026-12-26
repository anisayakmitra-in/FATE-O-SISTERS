// Copyright (C) 2026 ANISAYAK MITRA
// SPDX-License-Identifier: GPL-3.0-or-later
//
// 100% Pure Rust Byte-Level BPE Tokenizer for MOIRA (`#![forbid(unsafe_code)]`).
// - Base vocabulary `0..=255` = raw UTF-8 bytes (zero `<unk>` tokens on any language or code).
// - Learned merge pairs `256..vocab_size` stored cleanly as JSON (`tokenizer.json`).
// - Exact lossless `decode(encode(text)) == text` guarantee.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MoiraBpeTokenizer {
    pub vocab_size: usize,
    /// Ordered merge rules: `merges[i] = (a, b)` merges `(a, b) -> (256 + i)`.
    pub merges: Vec<(u32, u32)>,
    #[serde(skip)]
    pair_rank: HashMap<(u32, u32), (usize, u32)>,
}

impl MoiraBpeTokenizer {
    /// Byte-only fallback tokenizer (`vocab_size = 256`, zero merges).
    pub fn byte_only() -> Self {
        Self {
            vocab_size: 256,
            merges: Vec::new(),
            pair_rank: HashMap::new(),
        }
    }

    fn rebuild_index(&mut self) {
        self.pair_rank.clear();
        for (idx, &pair) in self.merges.iter().enumerate() {
            self.pair_rank.insert(pair, (idx, 256 + idx as u32));
        }
        self.vocab_size = 256 + self.merges.len();
    }

    /// Trains deterministic Byte-Level BPE merge rules up to `target_vocab_size` (min 256).
    pub fn train_from_texts(texts: &[String], target_vocab_size: usize) -> Self {
        let max_merges = target_vocab_size.saturating_sub(256);
        let mut seqs: Vec<Vec<u32>> = texts
            .iter()
            .filter(|t| !t.is_empty())
            .map(|t| t.as_bytes().iter().map(|&b| b as u32).collect())
            .collect();

        let mut merges = Vec::with_capacity(max_merges);
        for m in 0..max_merges {
            let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
            for seq in &seqs {
                for w in seq.windows(2) {
                    *counts.entry((w[0], w[1])).or_insert(0) += 1;
                }
            }
            let best = counts
                .into_iter()
                .filter(|&(_, c)| c >= 2)
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
            let Some((best_pair, _)) = best else {
                break;
            };
            let new_id = 256 + m as u32;
            merges.push(best_pair);

            for seq in &mut seqs {
                if seq.len() < 2 {
                    continue;
                }
                let mut next = Vec::with_capacity(seq.len());
                let mut i = 0;
                while i < seq.len() {
                    if i + 1 < seq.len() && seq[i] == best_pair.0 && seq[i + 1] == best_pair.1 {
                        next.push(new_id);
                        i += 2;
                    } else {
                        next.push(seq[i]);
                        i += 1;
                    }
                }
                *seq = next;
            }
        }

        let mut tok = Self {
            vocab_size: 256 + merges.len(),
            merges,
            pair_rank: HashMap::new(),
        };
        tok.rebuild_index();
        tok
    }

    /// Encodes UTF-8 text into BPE token IDs using greedy lowest-rank merges.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = text.as_bytes().iter().map(|&b| b as u32).collect();
        if self.merges.is_empty() || ids.len() < 2 {
            return ids;
        }
        loop {
            let mut best: Option<(usize, u32, (u32, u32))> = None;
            for w in ids.windows(2) {
                let pair = (w[0], w[1]);
                if let Some(&(rank, new_id)) = self.pair_rank.get(&pair)
                    && best.is_none_or(|(b_rank, _, _)| rank < b_rank)
                {
                    best = Some((rank, new_id, pair));
                }
            }
            let Some((_, new_id, target_pair)) = best else {
                break;
            };
            let mut next = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == target_pair.0 && ids[i + 1] == target_pair.1 {
                    next.push(new_id);
                    i += 2;
                } else {
                    next.push(ids[i]);
                    i += 1;
                }
            }
            ids = next;
            if ids.len() < 2 {
                break;
            }
        }
        ids
    }

    #[allow(dead_code)]
    fn expand_token(&self, id: u32, out: &mut Vec<u8>) {
        if id < 256 {
            out.push(id as u8);
            return;
        }
        let idx = (id - 256) as usize;
        if let Some(&(a, b)) = self.merges.get(idx) {
            self.expand_token(a, out);
            self.expand_token(b, out);
        }
    }

    /// Losslessly decodes BPE token IDs back to UTF-8 text.
    #[allow(dead_code)]
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            self.expand_token(id, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?;
        std::fs::write(path, json)
    }

    pub fn load(path: &Path) -> std::io::Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let mut tok: Self = serde_json::from_str(&raw)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        tok.rebuild_index();
        Ok(tok)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bpe_training_compresses_text_and_roundtrips_losslessly() {
        let corpus = vec![
            "fn reason(state: Vec<f32>) -> Result<(), Error> { Ok(()) }".to_string(),
            "fn reason(state: Vec<f32>) -> Result<(), Error> { verify(state) }".to_string(),
            "fn verify(state: Vec<f32>) -> Result<(), Error> { Ok(()) }".to_string(),
        ];
        let tok = MoiraBpeTokenizer::train_from_texts(&corpus, 320);
        assert!(tok.vocab_size > 256);

        let sample = "fn reason(state: Vec<f32>) -> Result<(), Error>";
        let encoded = tok.encode(sample);
        assert!(
            encoded.len() < sample.len(),
            "BPE should compress repeated code tokens ({} < {})",
            encoded.len(),
            sample.len()
        );
        assert_eq!(tok.decode(&encoded), sample);
    }

    #[test]
    fn test_bpe_save_load_json_roundtrip() {
        let corpus = vec!["hello world hello world hello world".to_string()];
        let tok = MoiraBpeTokenizer::train_from_texts(&corpus, 270);
        let tmp = std::env::temp_dir().join("moira_test_bpe_tokenizer.json");
        tok.save(&tmp).expect("save tokenizer");
        let loaded = MoiraBpeTokenizer::load(&tmp).expect("load tokenizer");
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(tok.vocab_size, loaded.vocab_size);
        assert_eq!(tok.encode("hello world"), loaded.encode("hello world"));
        assert_eq!(loaded.decode(&loaded.encode("hello world")), "hello world");
    }
}
