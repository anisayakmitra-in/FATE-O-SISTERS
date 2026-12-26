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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GuardrailMode {
    Enabled,
    Disabled,
}

impl GuardrailMode {
    pub fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "off" | "0" | "false" | "disabled" => Self::Disabled,
            _ => Self::Enabled,
        }
    }

    pub fn from_env() -> Self {
        std::env::var("MOIRA_GUARDRAIL")
            .map(|v| Self::parse(&v))
            .unwrap_or(Self::Enabled)
    }
}

/// Capability gate with Guardrail ON/OFF toggle (works standalone or under external harnesses).
///
/// - `GuardrailMode::Enabled` (default): fail-closed — unregistered tools denied; side-effecting
///   calls require a single-use SHA-256 bound approval permit.
/// - `GuardrailMode::Disabled` (`--guardrail off` / `MOIRA_GUARDRAIL=off`): pass-through mode so
///   operators or external harnesses can manage their own policy layer while retaining digests.
#[allow(dead_code)]
pub struct OpenToolGate {
    guardrail: GuardrailMode,
    registered_tools: BTreeSet<String>,
    consumed_permits: BTreeSet<String>,
}

impl Default for OpenToolGate {
    fn default() -> Self {
        Self::new()
    }
}

#[allow(dead_code)]
impl OpenToolGate {
    pub fn new() -> Self {
        Self::with_guardrail(GuardrailMode::Enabled)
    }

    pub fn with_guardrail(guardrail: GuardrailMode) -> Self {
        Self {
            guardrail,
            registered_tools: BTreeSet::new(),
            consumed_permits: BTreeSet::new(),
        }
    }

    /// Initializes gate honoring `MOIRA_GUARDRAIL=on|off` for external harness integration.
    pub fn from_env() -> Self {
        Self::with_guardrail(GuardrailMode::from_env())
    }

    pub fn set_guardrail(&mut self, mode: GuardrailMode) {
        self.guardrail = mode;
    }

    pub fn guardrail_mode(&self) -> GuardrailMode {
        self.guardrail
    }

    pub fn register_tool(&mut self, name: impl Into<String>) {
        self.registered_tools.insert(name.into());
    }

    /// Evaluates policy before execution.
    pub fn evaluate(&self, inv: &ToolInvocation) -> PolicyDecision {
        if self.guardrail == GuardrailMode::Disabled {
            return PolicyDecision::Allow;
        }
        if !self.registered_tools.contains(&inv.tool_name) {
            return PolicyDecision::Deny;
        }
        if inv.dry_run || inv.side_effect == SideEffectLevel::ReadOnly {
            return PolicyDecision::Allow;
        }
        PolicyDecision::RequireHumanApproval
    }

    /// Consumes a single-use approval permit bound to `inv.request_digest()`.
    /// When `GuardrailMode::Disabled`, succeeds immediately without requiring a permit.
    pub fn authorize_with_permit(
        &mut self,
        inv: &ToolInvocation,
        permit: &ApprovalPermit,
        now_epoch_secs: u64,
    ) -> Result<(), String> {
        if self.guardrail == GuardrailMode::Disabled {
            return Ok(());
        }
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
        assert_eq!(gate.guardrail_mode(), GuardrailMode::Enabled);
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
        assert!(gate.authorize_with_permit(&inv, &permit, 1500).is_ok());
        assert!(gate.authorize_with_permit(&inv, &permit, 1501).is_err());

        let rogue = ToolInvocation {
            tool_name: "raw_shell".into(),
            ..inv.clone()
        };
        assert_eq!(gate.evaluate(&rogue), PolicyDecision::Deny);

        // Toggle Guardrail OFF (e.g. external harness handles its own policy)
        gate.set_guardrail(GuardrailMode::Disabled);
        assert_eq!(gate.evaluate(&rogue), PolicyDecision::Allow);
        assert!(gate.authorize_with_permit(&inv, &permit, 9999).is_ok());

        // Toggle Guardrail back ON -> fail-closed immediately restored
        gate.set_guardrail(GuardrailMode::Enabled);
        assert_eq!(gate.evaluate(&rogue), PolicyDecision::Deny);
    }

    #[test]
    fn test_guardrail_mode_parser() {
        assert_eq!(GuardrailMode::parse("off"), GuardrailMode::Disabled);
        assert_eq!(GuardrailMode::parse("false"), GuardrailMode::Disabled);
        assert_eq!(GuardrailMode::parse("0"), GuardrailMode::Disabled);
        assert_eq!(GuardrailMode::parse("on"), GuardrailMode::Enabled);
        assert_eq!(GuardrailMode::parse("anything"), GuardrailMode::Enabled);
    }
}
