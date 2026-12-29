//! Schema, evidence and graph integrity. No tool dispatch.
use crate::{contract::*, registry};
use std::collections::{HashMap, HashSet};
type Check = Result<(), &'static str>;

fn valid_text(text: &str) -> bool {
    !text.trim().is_empty()
        && text.len() <= 65536
        && !text.chars().any(|c| c.is_control() && !c.is_whitespace())
}

fn evidence(request: Option<&Request>, span: Option<&Span>) -> Check {
    match (request.map(|r| &r.source), span) {
        (None, None) => Ok(()),
        (Some(Source::Text { text }), Some(Span::Bytes { start, end }))
            if text.get(*start..*end).is_some_and(valid_text) =>
        {
            Ok(())
        }
        (
            Some(Source::Audio {
                samples,
                sample_rate,
            }),
            Some(Span::Milliseconds { start, end }),
        ) if start < end
            && u64::from(*end) * u64::from(*sample_rate) <= samples.len() as u64 * 1000 =>
        {
            Ok(())
        }
        _ => Err("invalid evidence"),
    }
}

fn parameters(op: &Operation, entry: &registry::Entry, missing: &HashSet<(&str, &str)>) -> Check {
    let p = &op.parameters;
    let fields = serde_json::to_value(p).map_err(|_| "parameter serialization")?;
    let fields = fields.as_object().ok_or("parameters")?;
    if fields.iter().any(|(k, v)| {
        !entry.required.contains(k) && !entry.optional.contains(k)
            || v.as_str().is_some_and(|s| s.len() > 1024 || !valid_text(s))
    }) || entry.required.iter().any(|k| !fields.contains_key(k))
    {
        return Err("parameter schema");
    }
    let absent = |key: &str| missing.contains(&(op.id.as_str(), key));
    if entry.approval && !op.constraints.approval_required {
        return Err("approval constraint required");
    }
    match entry.id.as_str() {
        "payment" => {
            let (whole, fraction) = p
                .amount
                .as_deref()
                .and_then(|v| v.split_once('.'))
                .ok_or("decimal amount")?;
            if whole.is_empty()
                || whole.len() > 16
                || fraction.len() != 2
                || !whole
                    .bytes()
                    .chain(fraction.bytes())
                    .all(|b| b.is_ascii_digit())
                || !p
                    .currency
                    .as_deref()
                    .is_some_and(|c| c.len() == 3 && c.bytes().all(|b| b.is_ascii_uppercase()))
            {
                return Err("invalid money");
            }
        }
        "reminder.create" => {
            if !matches!(p.hour, Some(1..=12))
                || !matches!(p.am_or_pm.as_deref(), None | Some("am" | "pm"))
                || p.am_or_pm.is_none() != absent("am_or_pm")
            {
                return Err("invalid reminder time");
            }
        }
        "message.send" if p.recipient_identity.is_none() != absent("recipient_identity") => {
            return Err("unresolved recipient")
        }
        "invoice.search" if !matches!(p.payment_status.as_deref(), Some("paid" | "unpaid")) => {
            return Err("payment status")
        }
        "report.generate" if p.format.as_deref() != Some("pdf") => return Err("report format"),
        _ => {}
    }
    Ok(())
}

/// Reject unknown, duplicate, dangling, circular or inconsistent plans.
pub fn validate(plan: &SemanticIr) -> Check {
    let catalog = registry::load()?;
    if plan.dsl_version != catalog.version
        || plan.operations.len() > 128
        || plan.unresolved.len() > 128
    {
        return Err("version or plan size");
    }
    if let Some(r) = &plan.request {
        if r.version != catalog.version || r.language != plan.language {
            return Err("request mismatch");
        }
        match &r.source {
            Source::Text { text } if valid_text(text) => {}
            Source::Audio {
                sample_rate,
                samples,
            } if (8000..=96000).contains(sample_rate)
                && !samples.is_empty()
                && samples.len() <= 480000 => {}
            _ => return Err("invalid source"),
        }
    }
    match plan.status {
        Status::Understood if !plan.unresolved.is_empty() || plan.operations.is_empty() => {
            return Err("incomplete plan")
        }
        Status::NeedsClarification if plan.unresolved.is_empty() => {
            return Err("missing clarification")
        }
        Status::UnknownIntent | Status::UnsupportedCapability if !plan.operations.is_empty() => {
            return Err("unexpected operations")
        }
        _ => {}
    }
    let mut missing = HashSet::new();
    for m in &plan.unresolved {
        let op = plan
            .operations
            .iter()
            .find(|x| x.id == m.operation)
            .ok_or("invalid clarification")?;
        if !matches!(
            (op.intent.as_str(), m.field.as_str()),
            ("reminder.create", "am_or_pm") | ("message.send", "recipient_identity")
        ) || !missing.insert((m.operation.as_str(), m.field.as_str()))
        {
            return Err("invalid clarification");
        }
    }
    let mut seen = HashMap::new();
    for op in &plan.operations {
        let entry = catalog
            .intents
            .iter()
            .find(|e| e.id == op.intent)
            .ok_or("unknown capability")?;
        if op.id.is_empty()
            || op.id.len() > 64
            || !op
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || seen.contains_key(op.id.as_str())
            || op.depends_on.len() > 128
        {
            return Err("invalid id or graph size");
        }
        evidence(plan.request.as_ref(), op.evidence.as_ref())?;
        parameters(op, entry, &missing)?;
        let mut deps = HashSet::new();
        for id in &op.depends_on {
            if !seen.contains_key(id.as_str()) || !deps.insert(id.as_str()) {
                return Err("invalid or forward dependency");
            }
        }
        match (&op.inputs.invoices, op.intent.as_str()) {
            (Some(reference), "finance.sum") => {
                let id = reference
                    .r#ref
                    .strip_suffix(".results")
                    .ok_or("invalid field")?;
                if !deps.contains(id) || seen.get(id) != Some(&"invoice.search") {
                    return Err("unbound reference");
                }
            }
            (None, "finance.sum") | (Some(_), _) => return Err("invalid inputs"),
            _ => {}
        }
        seen.insert(op.id.as_str(), op.intent.as_str());
    }
    Ok(())
}
