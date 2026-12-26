// Copyright (C) 2026 ANISAYAK MITRA
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Standalone MOIRA Agentic Task Graph & Durable Checkpoint Engine.
// Harness-agnostic, zero external host coupling, `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use crate::ct_cec::EffortLevel;
use crate::pnn::Sha256;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NodeStatus {
    Pending,
    Running,
    WaitingApproval,
    Verified,
    Failed,
    RolledBack,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskNode {
    pub id: String,
    pub description: String,
    pub depends_on: Vec<String>,
    pub status: NodeStatus,
    pub attempts: usize,
    pub max_attempts: usize,
    pub last_receipt_sha256: Option<String>,
    pub last_error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AgentTaskGraph {
    pub goal: String,
    pub effort: EffortLevel,
    pub total_steps_used: usize,
    pub max_steps: usize,
    pub nodes: BTreeMap<String, TaskNode>,
}

#[allow(dead_code)]
impl AgentTaskGraph {
    pub fn new(goal: impl Into<String>, effort: EffortLevel) -> Self {
        Self {
            goal: goal.into(),
            effort,
            total_steps_used: 0,
            max_steps: effort.max_agent_steps(),
            nodes: BTreeMap::new(),
        }
    }

    pub fn add_node(
        &mut self,
        id: impl Into<String>,
        description: impl Into<String>,
        depends_on: Vec<String>,
        max_attempts: usize,
    ) -> Result<(), String> {
        let id = id.into();
        if depends_on.iter().any(|d| d == &id) {
            return Err(format!("self-dependency cycle detected on node '{id}'"));
        }
        self.nodes.insert(
            id.clone(),
            TaskNode {
                id,
                description: description.into(),
                depends_on,
                status: NodeStatus::Pending,
                attempts: 0,
                max_attempts: max_attempts.max(1),
                last_receipt_sha256: None,
                last_error: None,
            },
        );
        if self.has_cycle() {
            return Err("dependency cycle detected in agent task graph".to_string());
        }
        Ok(())
    }

    /// Detects dependency cycles via Kahn's topological sort (`O(V + E)`).
    pub fn has_cycle(&self) -> bool {
        let mut in_deg: BTreeMap<&str, usize> =
            self.nodes.keys().map(|k| (k.as_str(), 0)).collect();
        let mut adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for (id, node) in &self.nodes {
            for dep in &node.depends_on {
                if self.nodes.contains_key(dep) {
                    adj.entry(dep.as_str()).or_default().push(id.as_str());
                    *in_deg.entry(id.as_str()).or_insert(0) += 1;
                }
            }
        }
        let mut queue: Vec<&str> = in_deg
            .iter()
            .filter_map(|(&k, &d)| (d == 0).then_some(k))
            .collect();
        let mut visited = 0usize;
        while let Some(u) = queue.pop() {
            visited += 1;
            if let Some(nbrs) = adj.get(u) {
                for &v in nbrs {
                    let e = in_deg.get_mut(v).expect("node present");
                    *e -= 1;
                    if *e == 0 {
                        queue.push(v);
                    }
                }
            }
        }
        visited != self.nodes.len()
    }

    /// Returns the next runnable `Pending` node whose dependencies are all `Verified`.
    pub fn next_runnable(&self) -> Option<String> {
        if self.total_steps_used >= self.max_steps {
            return None;
        }
        for (id, node) in &self.nodes {
            if node.status != NodeStatus::Pending {
                continue;
            }
            let deps_ok = node.depends_on.iter().all(|d| {
                self.nodes
                    .get(d)
                    .is_some_and(|n| n.status == NodeStatus::Verified)
            });
            if deps_ok {
                return Some(id.clone());
            }
        }
        None
    }

    /// Transitions a node to `Running`, enforcing both global effort budget and per-node retry cap.
    pub fn start_node(&mut self, id: &str) -> Result<(), String> {
        if self.total_steps_used >= self.max_steps {
            return Err("effort step budget exhausted".to_string());
        }
        let node = self
            .nodes
            .get_mut(id)
            .ok_or_else(|| format!("unknown node '{id}'"))?;
        if node.attempts >= node.max_attempts {
            return Err(format!("loop guard: node '{id}' exceeded max_attempts"));
        }
        node.attempts += 1;
        node.status = NodeStatus::Running;
        self.total_steps_used += 1;
        Ok(())
    }

    pub fn mark_waiting_approval(&mut self, id: &str) -> Result<(), String> {
        let node = self
            .nodes
            .get_mut(id)
            .ok_or_else(|| format!("unknown node '{id}'"))?;
        node.status = NodeStatus::WaitingApproval;
        Ok(())
    }

    pub fn mark_verified(&mut self, id: &str, receipt_sha256: String) -> Result<(), String> {
        let node = self
            .nodes
            .get_mut(id)
            .ok_or_else(|| format!("unknown node '{id}'"))?;
        node.status = NodeStatus::Verified;
        node.last_receipt_sha256 = Some(receipt_sha256);
        node.last_error = None;
        Ok(())
    }

    pub fn mark_failed_or_retry(&mut self, id: &str, error: String) -> Result<NodeStatus, String> {
        let node = self
            .nodes
            .get_mut(id)
            .ok_or_else(|| format!("unknown node '{id}'"))?;
        node.last_error = Some(error);
        if node.attempts < node.max_attempts {
            node.status = NodeStatus::Pending;
        } else {
            node.status = NodeStatus::Failed;
        }
        Ok(node.status)
    }

    pub fn mark_rolled_back(&mut self, id: &str) -> Result<(), String> {
        let node = self
            .nodes
            .get_mut(id)
            .ok_or_else(|| format!("unknown node '{id}'"))?;
        node.status = NodeStatus::RolledBack;
        Ok(())
    }

    /// Deterministic SHA-256 checkpoint digest for crash-safe pause/resume auditing.
    pub fn checkpoint_digest(&self) -> String {
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        let mut h = Sha256::new();
        h.update(&bytes);
        h.finalize_hex()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_task_graph_dependencies_retry_guard_and_checkpoint() {
        let mut g = AgentTaskGraph::new("Ship verified patch", EffortLevel::Low);
        g.add_node("plan", "Analyze issue", vec![], 2).unwrap();
        g.add_node("edit", "Apply fix", vec!["plan".into()], 2)
            .unwrap();
        assert_eq!(g.next_runnable().as_deref(), Some("plan"));

        g.start_node("plan").unwrap();
        g.mark_verified("plan", "abc123".into()).unwrap();
        assert_eq!(g.next_runnable().as_deref(), Some("edit"));

        // First failure -> re-queued Pending; second failure -> terminal Failed (loop guard)
        g.start_node("edit").unwrap();
        assert_eq!(
            g.mark_failed_or_retry("edit", "compile err".into())
                .unwrap(),
            NodeStatus::Pending
        );
        g.start_node("edit").unwrap();
        assert_eq!(
            g.mark_failed_or_retry("edit", "compile err 2".into())
                .unwrap(),
            NodeStatus::Failed
        );
        assert!(g.start_node("edit").is_err());
        assert_eq!(g.checkpoint_digest().len(), 64);
    }

    #[test]
    fn test_task_graph_rejects_cycles() {
        let mut g = AgentTaskGraph::new("Cycle check", EffortLevel::Medium);
        g.add_node("a", "step a", vec!["b".into()], 1).unwrap();
        let err = g.add_node("b", "step b", vec!["a".into()], 1);
        assert!(err.is_err());
    }
}
