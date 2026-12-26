// Copyright (C) 2026 ANISAYAK MITRA
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Standalone Harness-Agnostic Open Tool Protocol & Single-Use Permit Boundary.
// Completely decoupled from any external host app; `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use crate::pnn::Sha256;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SideEffectLevel {
    ReadOnly,
    ReversibleWrite,
    Destructive,
    Network,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolInvocation {
    pub tool_name: String,
    pub args_json: String,
    pub side_effect: SideEffectLevel,
    pub idempotency_key: String,
    pub timeout_ms: u64,
    pub dry_run: bool,
}

#[allow(dead_code)]
impl ToolInvocation {
    /// Domain-separated SHA-256 digest binding tool name, arguments, effect class, and idempotency key.
    pub fn request_digest(&self) -> String {
        let canonical = format!(
            "MOIRA-TOOL-V1|{}|{:?}|{}|{}|{}",
            self.tool_name, self.side_effect, self.idempotency_key, self.dry_run, self.args_json
        );
        let mut h = Sha256::new();
        h.update(canonical.as_bytes());
        h.finalize_hex()
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ApprovalPermit {
    pub permit_id: String,
    pub bound_request_digest: String,
    pub approver: String,
    pub expires_epoch_secs: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PolicyDecision {
    Allow,
    RequireHumanApproval,
    Deny,
}

/// Fail-closed capability gate with single-use digest-bound permits and replay prevention.
#[allow(dead_code)]
#[derive(Default)]
pub struct OpenToolGate {
    registered_tools: BTreeSet<String>,
    consumed_permits: BTreeSet<String>,
}

#[allow(dead_code)]
impl OpenToolGate {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_tool(&mut self, name: impl Into<String>) {
        self.registered_tools.insert(name.into());
    }

    /// Evaluates policy before execution: unregistered tools denied; dry-runs & read-only allowed;
    /// side-effecting calls require an explicit single-use permit.
    pub fn evaluate(&self, inv: &ToolInvocation) -> PolicyDecision {
        if !self.registered_tools.contains(&inv.tool_name) {
            return PolicyDecision::Deny;
        }
        if inv.dry_run || inv.side_effect == SideEffectLevel::ReadOnly {
            return PolicyDecision::Allow;
        }
        PolicyDecision::RequireHumanApproval
    }

    /// Consumes a single-use approval permit bound to `inv.request_digest()`.
    /// Rejects expired, mismatched, or replayed permits fail-closed.
    pub fn authorize_with_permit(
        &mut self,
        inv: &ToolInvocation,
        permit: &ApprovalPermit,
        now_epoch_secs: u64,
    ) -> Result<(), String> {
        if !self.registered_tools.contains(&inv.tool_name) {
            return Err("unregistered tool denied".to_string());
        }
        if now_epoch_secs > permit.expires_epoch_secs {
            return Err("approval permit expired".to_string());
        }
        if self.consumed_permits.contains(&permit.permit_id) {
            return Err("replay rejected: approval permit already consumed".to_string());
        }
        let expected = inv.request_digest();
        if permit.bound_request_digest != expected {
            return Err("digest mismatch: permit not bound to this exact invocation".to_string());
        }
        self.consumed_permits.insert(permit.permit_id.clone());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fail_closed_tool_gate_and_single_use_permit_replay_rejection() {
        let mut gate = OpenToolGate::new();
        gate.register_tool("fs_write");

        let inv = ToolInvocation {
            tool_name: "fs_write".into(),
            args_json: r#"{"path":"README.md"}"#.into(),
            side_effect: SideEffectLevel::ReversibleWrite,
            idempotency_key: "req-1".into(),
            timeout_ms: 5000,
            dry_run: false,
        };
        assert_eq!(gate.evaluate(&inv), PolicyDecision::RequireHumanApproval);

        let permit = ApprovalPermit {
            permit_id: "perm-001".into(),
            bound_request_digest: inv.request_digest(),
            approver: "operator".into(),
            expires_epoch_secs: 2000,
        };
        // First use succeeds
        assert!(gate.authorize_with_permit(&inv, &permit, 1500).is_ok());
        // Replay fails closed
        assert!(gate.authorize_with_permit(&inv, &permit, 1501).is_err());

        // Unregistered tool denied
        let rogue = ToolInvocation {
            tool_name: "raw_shell".into(),
            ..inv
        };
        assert_eq!(gate.evaluate(&rogue), PolicyDecision::Deny);
    }
}
