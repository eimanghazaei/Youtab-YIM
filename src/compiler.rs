//! Convert supplied annotations into a checked graph and an inert DSL.
use crate::{contract::*, registry, validate::validate};
use serde::Serialize;

/// A validated plan has no dispatch method and cannot be deserialized directly.
#[derive(Serialize)]
#[serde(transparent)]
pub struct Dsl(SemanticIr);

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
pub fn compile(plan: SemanticIr) -> Result<Dsl, &'static str> {
    validate(&plan)?;
    Ok(Dsl(plan))
}
