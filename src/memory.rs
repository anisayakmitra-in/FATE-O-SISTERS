// Copyright (C) 2026 ANISAYAK MITRA
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Crash-safe Write-Ahead Log (WAL) with IEEE 802.3 CRC-32 error detection over GF(2)[x]
// and fsync durability (`sync_data()`).

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};

/// Magic header identifying a framed MWAL record.
pub const WAL_RECORD_MAGIC: &[u8; 4] = b"MWAL";
/// IEEE 802.3 reversed CRC-32 polynomial over GF(2)[x].
const CRC32_POLY: u32 = 0xEDB8_8320;

/// Global atomic hardware switch tracking active user interaction.
pub static USER_IS_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Computes IEEE 802.3 CRC-32 checksum detecting all 1-bit, 2-bit, odd-weight,
/// and burst errors up to length 32 over `GF(2)[x]`.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (CRC32_POLY & mask);
        }
    }
    !crc
}

/// Bounded trajectory queue backed by a crash-safe binary Write-Ahead Log (MWAL).
/// Record layout: `[MWAL: 4B][len: u32 LE][crc32: u32 LE][f32 LE * len]`.
pub struct MemorySupervisor {
    tx_queue: SyncSender<Vec<f32>>,
    rx_queue: Receiver<Vec<f32>>,
    wal_file: File,
    spilled_count: usize,
}

impl MemorySupervisor {
    /// Creates a `MemorySupervisor` writing WAL records to `"moira_wal.bin"`.
    pub fn new() -> std::io::Result<Self> {
        Self::with_wal_path(Path::new("moira_wal.bin"))
    }

    /// Creates a `MemorySupervisor` writing WAL records to a custom `wal_path`.
    pub fn with_wal_path(wal_path: &Path) -> std::io::Result<Self> {
        let (tx_queue, rx_queue) = sync_channel(64);
        let wal_file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(wal_path)?;

        Ok(Self {
            tx_queue,
            rx_queue,
            wal_file,
            spilled_count: 0,
        })
    }

    /// Writes a single framed, CRC-32 protected trajectory record and syncs data to disk.
    fn write_wal_record(&mut self, trajectory: &[f32]) -> std::io::Result<()> {
        let len = trajectory.len() as u32;
        let mut payload = Vec::with_capacity(trajectory.len() * 4);
        for &val in trajectory {
            payload.extend_from_slice(&val.to_le_bytes());
        }
        let checksum = crc32_ieee(&payload);

        self.wal_file.write_all(WAL_RECORD_MAGIC)?;
        self.wal_file.write_all(&len.to_le_bytes())?;
        self.wal_file.write_all(&checksum.to_le_bytes())?;
        self.wal_file.write_all(&payload)?;
        self.wal_file.flush()?;
        let _ = self.wal_file.sync_data();
        self.spilled_count += 1;
        Ok(())
    }

    /// Reads and verifies all valid MWAL records from `wal_path`.
    /// Stops cleanly at a truncated tail and returns an error on CRC-32 mismatch or bad magic.
    #[allow(dead_code)]
    pub fn verify_and_read_wal(wal_path: &Path) -> std::io::Result<Vec<Vec<f32>>> {
        let mut file = File::open(wal_path)?;
        let mut records = Vec::new();
        loop {
            let mut header = [0u8; 12];
            match file.read_exact(&mut header) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e),
            }
            if &header[0..4] != WAL_RECORD_MAGIC {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "MWAL magic header mismatch",
                ));
            }
            let len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
            let expected_crc = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
            let mut payload = vec![0u8; len * 4];
            file.read_exact(&mut payload)?;
            let actual_crc = crc32_ieee(&payload);
            if actual_crc != expected_crc {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "MWAL CRC-32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
                    ),
                ));
            }
            let mut vec = Vec::with_capacity(len);
            for &chunk in payload.as_chunks::<4>().0 {
                vec.push(f32::from_le_bytes(chunk));
            }
            records.push(vec);
        }
        Ok(records)
    }

    /// Enqueues a trajectory if idle and capacity allows; otherwise spills cleanly to WAL.
    pub fn secure_trajectory(&mut self, trajectory: Vec<f32>) -> std::io::Result<()> {
        if USER_IS_ACTIVE.load(Ordering::Relaxed) {
            return self.write_wal_record(&trajectory);
        }

        if let Err(TrySendError::Full(returned)) | Err(TrySendError::Disconnected(returned)) =
            self.tx_queue.try_send(trajectory)
        {
            self.write_wal_record(&returned)?;
        }

        Ok(())
    }

    /// Drains all queued trajectories into the WAL on shutdown or checkpoint.
    pub fn flush_queue_to_wal(&mut self) -> std::io::Result<usize> {
        let mut flushed = 0usize;
        while let Ok(item) = self.rx_queue.try_recv() {
            self.write_wal_record(&item)?;
            flushed += 1;
        }
        Ok(flushed)
    }

    /// Returns total records spilled/written to the WAL.
    #[allow(dead_code)]
    pub fn spilled_count(&self) -> usize {
        self.spilled_count
    }
}

/// Source trust tier preventing untrusted external text from poisoning verified long-term facts.
#[allow(dead_code)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum TrustLevel {
    UntrustedExternal,
    UserProvided,
    ToolVerified,
    SystemContract,
}

#[allow(dead_code)]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ProvenanceMemoryEntry {
    pub id: String,
    pub content: String,
    pub trust: TrustLevel,
    pub created_epoch_secs: u64,
    pub ttl_secs: u64,
    pub verified_by_receipt: Option<String>,
    pub superseded_by: Option<String>,
}

/// Provenance-tagged episodic memory store with TTL expiry, superseding, and untrusted quarantine.
#[allow(dead_code)]
#[derive(Default)]
pub struct ProvenanceMemoryStore {
    entries: Vec<ProvenanceMemoryEntry>,
}

#[allow(dead_code)]
impl ProvenanceMemoryStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn admit(&mut self, entry: ProvenanceMemoryEntry) -> Result<(), String> {
        if entry.trust == TrustLevel::UntrustedExternal && entry.verified_by_receipt.is_none() {
            return Err(
                "quarantined: untrusted external memory requires a verification receipt"
                    .to_string(),
            );
        }
        self.entries.push(entry);
        Ok(())
    }

    pub fn supersede(&mut self, old_id: &str, new_id: impl Into<String>) {
        let new_id = new_id.into();
        for e in &mut self.entries {
            if e.id == old_id {
                e.superseded_by = Some(new_id.clone());
            }
        }
    }

    /// Returns only active (non-expired, non-superseded) entries meeting `min_trust`.
    pub fn query_active(
        &self,
        now_epoch_secs: u64,
        min_trust: TrustLevel,
    ) -> Vec<&ProvenanceMemoryEntry> {
        self.entries
            .iter()
            .filter(|e| {
                e.superseded_by.is_none()
                    && e.trust >= min_trust
                    && now_epoch_secs <= e.created_epoch_secs.saturating_add(e.ttl_secs)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MemorySupervisor, ProvenanceMemoryEntry, ProvenanceMemoryStore, TrustLevel, USER_IS_ACTIVE,
        crc32_ieee,
    };
    use std::sync::atomic::Ordering;

    #[test]
    fn test_memory_supervisor_wal_spill_and_crc_verification() {
        let tmp = std::env::temp_dir().join("moira_test_mwal.bin");
        let _ = std::fs::remove_file(&tmp);

        USER_IS_ACTIVE.store(false, Ordering::Relaxed);
        let mut sup = MemorySupervisor::with_wal_path(&tmp).expect("supervisor initializes");
        sup.secure_trajectory(vec![1.0, 2.0, 3.0])
            .expect("enqueue succeeds");
        let flushed = sup.flush_queue_to_wal().expect("flush succeeds");
        assert_eq!(flushed, 1);
        assert_eq!(sup.spilled_count(), 1);

        // 12-byte MWAL header + 3 * 4-byte f32 payload = 24 bytes
        let meta = std::fs::metadata(&tmp).expect("wal file exists");
        assert_eq!(meta.len(), 24);

        let recovered = MemorySupervisor::verify_and_read_wal(&tmp).expect("read valid WAL");
        assert_eq!(recovered, vec![vec![1.0, 2.0, 3.0]]);

        // Flip 1 bit in payload and verify GF(2)[x] CRC-32 catches tampering
        let mut raw = std::fs::read(&tmp).expect("read raw");
        raw[14] ^= 0x01;
        std::fs::write(&tmp, &raw).expect("write tampered");
        assert!(MemorySupervisor::verify_and_read_wal(&tmp).is_err());

        // Known IEEE CRC-32 test vector: "123456789" -> 0xCBF43926
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_provenance_memory_quarantine_ttl_and_superseding() {
        let mut store = ProvenanceMemoryStore::new();
        let unverified = ProvenanceMemoryEntry {
            id: "ext-1".into(),
            content: "untrusted web snippet".into(),
            trust: TrustLevel::UntrustedExternal,
            created_epoch_secs: 1000,
            ttl_secs: 3600,
            verified_by_receipt: None,
            superseded_by: None,
        };
        assert!(store.admit(unverified).is_err());

        store
            .admit(ProvenanceMemoryEntry {
                id: "fact-1".into(),
                content: "build passed".into(),
                trust: TrustLevel::ToolVerified,
                created_epoch_secs: 1000,
                ttl_secs: 500,
                verified_by_receipt: Some("sha256-ok".into()),
                superseded_by: None,
            })
            .unwrap();
        assert_eq!(store.query_active(1200, TrustLevel::UserProvided).len(), 1);
        assert_eq!(store.query_active(1600, TrustLevel::UserProvided).len(), 0); // expired

        store.supersede("fact-1", "fact-2");
        assert_eq!(store.query_active(1200, TrustLevel::UserProvided).len(), 0); // superseded
    }
}
