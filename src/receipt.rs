//! Bounded in-memory test receipts. There is deliberately no external executor.
use crate::{compiler::Dsl, contract::Status};
use std::collections::{BTreeMap, BTreeSet};

/// Trusted harness context. This type is never deserialized from a request.
pub struct Harness {
    subject: String,
    resources: BTreeSet<String>,
    revoked: BTreeSet<String>,
    receipts: BTreeMap<String, Receipt>,
}
/// A single immutable approval bound to the exact plan and operation.
pub struct Approval {
    subject: String,
    operation: String,
    plan: [u8; 32],
    expires: u64,
}
/// Simulated in-memory outcome. Carries no user text or external identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Receipt {
    pub sequence: usize,
    plan: [u8; 32],
}
fn fingerprint(plan: &Dsl) -> Result<[u8; 32], &'static str> {
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    serde_json::to_writer(&mut digest, plan).map_err(|_| "plan digest")?;
    Ok(digest.finalize().into())
}
impl Harness {
    /// Construct a mock principal with explicit allowed operation names.
    pub fn new(subject: &str, allow: &[&str]) -> Result<Self, &'static str> {
        if subject.trim().is_empty()
            || subject.len() > 128
            || allow.len() > 128
            || allow.iter().any(|item| item.len() > 128)
        {
            return Err("mock policy");
        }
        Ok(Self {
            subject: subject.into(),
            resources: allow.iter().map(|s| s.to_string()).collect(),
            revoked: BTreeSet::new(),
            receipts: BTreeMap::new(),
        })
    }
    fn permitted(&self, plan: &Dsl, id: &str) -> Result<(), &'static str> {
        let p = plan.plan();
        if p.status != Status::Understood || !p.unresolved.is_empty() || p.request.is_none() {
            return Err("unresolved or missing evidence");
        }
        let op = p
            .operations
            .iter()
            .find(|x| x.id == id)
            .ok_or("unknown operation")?;
        if op.constraints.prohibited
            || !self.resources.contains(&op.intent)
            || self.revoked.contains(id)
        {
            return Err("denied");
        }
        Ok(())
    }
    /// Simulate a trusted, explicit approval for one mock operation.
    pub fn approve(&self, plan: &Dsl, id: &str, expires: u64) -> Result<Approval, &'static str> {
        self.permitted(plan, id)?;
        Ok(Approval {
            subject: self.subject.clone(),
            operation: id.into(),
            plan: fingerprint(plan)?,
            expires,
        })
    }
    /// Cancel an operation within this request-scoped harness.
    pub fn cancel(&mut self, id: &str) -> Result<(), &'static str> {
        if id.len() > 64 || self.revoked.len() >= 128 {
            return Err("cancellation limit");
        }
        self.revoked.insert(id.into());
        Ok(())
    }
    /// Resolve uncertain outcomes by checking the stored receipt first.
    pub fn lookup(&self, id: &str) -> Option<Receipt> {
        self.receipts.get(id).copied()
    }
    /// Write one mock receipt only after validation, authorization and dependency checks.
    pub fn record(
        &mut self,
        plan: &Dsl,
        approval: &Approval,
        now: u64,
    ) -> Result<Receipt, &'static str> {
        let id = &approval.operation;
        self.permitted(plan, id)?;
        let hash = fingerprint(plan)?;
        if now >= approval.expires || self.subject != approval.subject || approval.plan != hash {
            return Err("invalid approval");
        }
        if let Some(prior) = self.lookup(id) {
            return if prior.plan == hash {
                Ok(prior)
            } else {
                Err("conflicting replay")
            };
        }
        if self.receipts.len() >= 128 {
            return Err("receipt limit");
        }
        let op = plan
            .plan()
            .operations
            .iter()
            .find(|x| &x.id == id)
            .ok_or("operation")?;
        if op
            .depends_on
            .iter()
            .any(|dep| self.lookup(dep).is_none_or(|item| item.plan != hash))
        {
            return Err("prerequisite");
        }
        let result = Receipt {
            sequence: self.receipts.len() + 1,
            plan: hash,
        };
        self.receipts.insert(id.clone(), result);
        Ok(result)
    }
}
