//! Convert supplied annotations into a checked graph and an inert DSL.
use crate::{contract::*, registry, validate::validate};
use serde::Serialize;

/// A validated plan has no dispatch method and cannot be deserialized directly.
#[derive(Serialize)]
#[serde(transparent)]
pub struct Dsl(SemanticIr);

impl Dsl {
    /// Inspect a plan without exposing a mutable or authorized operation.
    pub fn plan(&self) -> &SemanticIr {
        &self.0
    }
}

/// Preserve all ambiguity and prohibitions without predicting missing labels.
pub fn annotate(record: Annotation) -> Result<SemanticIr, &'static str> {
    let end = record.text.len();
    let unresolved: Vec<_> = record
        .ambiguity
        .into_iter()
        .map(|field| Missing {
            operation: "op_1".into(),
            field,
        })
        .collect();
    let version = registry::load()?.version;
    let ir = SemanticIr {
        dsl_version: version.clone(),
        language: record.language,
        status: if unresolved.is_empty() {
            Status::Understood
        } else {
            Status::NeedsClarification
        },
        request: Some(Request {
            version,
            language: record.language,
            source: Source::Text { text: record.text },
        }),
        operations: vec![Operation {
            id: "op_1".into(),
            intent: record.intent,
            evidence: Some(Span::Bytes { start: 0, end }),
            parameters: record.entities,
            inputs: Inputs::default(),
            depends_on: vec![],
            constraints: record.constraints,
        }],
        unresolved,
    };
    validate(&ir)?;
    Ok(ir)
}

/// Revalidate even if an IR was edited between construction and compilation.
pub fn compile(mut plan: SemanticIr) -> Result<Dsl, &'static str> {
    if plan.operations.len() > 128 || plan.operations.iter().any(|op| op.depends_on.len() > 128) {
        return Err("graph size");
    }
    let mut pending = std::mem::take(&mut plan.operations);
    let mut sorted = Vec::with_capacity(pending.len());
    let mut known = std::collections::HashSet::new();
    while !pending.is_empty() {
        let next = pending
            .iter()
            .position(|op| op.depends_on.iter().all(|id| known.contains(id)))
            .ok_or("cycle or missing dependency")?;
        let node = pending.remove(next);
        if !known.insert(node.id.clone()) {
            return Err("duplicate id");
        }
        sorted.push(node);
    }
    plan.operations = sorted;
    validate(&plan)?;
    Ok(Dsl(plan))
}
