//! Validate plans ordered by dependency. No tool dispatch is exposed.
use crate::contract::{SemanticIr, Status};
use std::collections::HashSet;
pub fn validate(plan: &SemanticIr) -> Result<(), &'static str> {
    if plan.dsl_version != "1.0" || plan.operations.len() > 128 {
        return Err("version or plan size");
    }
    if plan.status == Status::Understood
        && (!plan.unresolved.is_empty() || plan.operations.is_empty())
    {
        return Err("incomplete plan");
    }
    let mut seen = HashSet::new();
    for op in &plan.operations {
        if op.id.is_empty()
            || op.id.contains('.')
            || op.intent.trim().is_empty()
            || op.depends_on.iter().any(|id| !seen.contains(id))
        {
            return Err("invalid or forward dependency");
        }
        for input in op.inputs.values() {
            let (id, field) = input.r#ref.split_once('.').ok_or("missing field")?;
            if field.is_empty() || !op.depends_on.iter().any(|dep| dep == id) {
                return Err("unbound reference");
            }
        }
        if !seen.insert(op.id.clone()) {
            return Err("duplicate id");
        }
    }
    if plan
        .unresolved
        .iter()
        .any(|m| !seen.contains(&m.operation) || m.field.trim().is_empty())
    {
        return Err("invalid clarification");
    }
    Ok(())
}
