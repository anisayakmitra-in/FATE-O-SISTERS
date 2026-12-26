// Copyright (C) 2026 ANISAYAK MITRA
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Standalone MOIRA Verify-Before-Commit Engine.
// Produces SHA-256 verification receipts and structured failure deltas for bounded self-correction.

#![forbid(unsafe_code)]

use crate::pnn::Sha256;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CheckKind {
    SchemaValid,
    ExitCodeZero,
    HashMatched,
    TestPassed,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckOutcome {
    pub kind: CheckKind,
    pub passed: bool,
    pub detail: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CommitVerdict {
    Commit,
    ReplanWithDelta,
    RollbackAndAbort,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerificationReceipt {
    pub node_id: String,
    pub all_passed: bool,
    pub checks: Vec<CheckOutcome>,
    pub failure_delta: Option<String>,
    pub receipt_sha256: String,
}

pub fn verify_before_commit(
    node_id: &str,
    checks: Vec<CheckOutcome>,
    attempts_used: usize,
    max_attempts: usize,
) -> (CommitVerdict, VerificationReceipt) {
    let all_passed = !checks.is_empty() && checks.iter().all(|c| c.passed);
    let failure_delta = if all_passed {
        None
    } else {
        let msgs: Vec<String> = checks
            .iter()
            .filter(|c| !c.passed)
            .map(|c| format!("{:?}: {}", c.kind, c.detail))
            .collect();
        Some(if msgs.is_empty() {
            "no verification checks supplied (fail-closed)".to_string()
        } else {
            msgs.join(" | ")
        })
    };

    let payload = format!(
        "MOIRA-VERIFY-V1|{node_id}|{all_passed}|{}",
        failure_delta.as_deref().unwrap_or("ok")
    );
    let mut h = Sha256::new();
    h.update(payload.as_bytes());
    let receipt_sha256 = h.finalize_hex();

    let verdict = if all_passed {
        CommitVerdict::Commit
    } else if attempts_used < max_attempts {
        CommitVerdict::ReplanWithDelta
    } else {
        CommitVerdict::RollbackAndAbort
    };

    (
        verdict,
        VerificationReceipt {
            node_id: node_id.to_string(),
            all_passed,
            checks,
            failure_delta,
            receipt_sha256,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_verify_before_commit_transitions_and_fail_closed_empty() {
        let (v_empty, r_empty) = verify_before_commit("n1", vec![], 1, 2);
        assert_eq!(v_empty, CommitVerdict::ReplanWithDelta);
        assert!(!r_empty.all_passed);

        let (v_abort, _) = verify_before_commit(
            "n1",
            vec![CheckOutcome {
                kind: CheckKind::TestPassed,
                passed: false,
                detail: "unit test failed".into(),
            }],
            2,
            2,
        );
        assert_eq!(v_abort, CommitVerdict::RollbackAndAbort);

        let (v_ok, r_ok) = verify_before_commit(
            "n1",
            vec![
                CheckOutcome {
                    kind: CheckKind::SchemaValid,
                    passed: true,
                    detail: "valid json".into(),
                },
                CheckOutcome {
                    kind: CheckKind::TestPassed,
                    passed: true,
                    detail: "all passed".into(),
                },
            ],
            1,
            2,
        );
        assert_eq!(v_ok, CommitVerdict::Commit);
        assert!(r_ok.all_passed);
        assert_eq!(r_ok.receipt_sha256.len(), 64);
    }
}
