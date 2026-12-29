//! Versioned, inert wire types. An annotation is supplied by the caller.
use serde::{Deserialize, Serialize};

/// Supported languages with equal priority.
#[derive(Deserialize, Serialize, Debug, Copy, Clone, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    Fa,
    Nl,
    En,
}

/// Exactly one modality. Audio samples are signed mono PCM.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "snake_case")]
pub enum Source {
    Text { text: String },
    Audio { sample_rate: u32, samples: Vec<i16> },
}

/// A request carries no identity or permission.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub version: String,
    pub language: Language,
    pub source: Source,
}

/// Half-open text byte or audio millisecond offsets.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields, tag = "unit", rename_all = "snake_case")]
pub enum Span {
    Bytes { start: usize, end: usize },
    Milliseconds { start: u32, end: u32 },
}

/// Semantic outcomes are independent of authorization.
#[derive(Deserialize, Serialize, PartialEq, Debug)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Understood,
    NeedsClarification,
    UnknownIntent,
    UnsupportedCapability,
    ConflictingConstraints,
    InsufficientContext,
}

/// An annotated graph. The original section 7 wire example lacks a request.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticIr {
    pub dsl_version: String,
    pub language: Language,
    pub status: Status,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<Request>,
    pub operations: Vec<Operation>,
    #[serde(default)]
    pub unresolved: Vec<Missing>,
}

/// A field that must stay unresolved until clarified.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Missing {
    pub operation: String,
    pub field: String,
}

/// Preserve exact financial strings. Validation binds fields to their intent.
#[derive(Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Parameters {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub amount: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub currency: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payment_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub period: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recipient_role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recipient_identity: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recipient: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub date: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hour: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub am_or_pm: Option<String>,
}

/// Typed, named inputs prevent duplicate bindings.
#[derive(Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Inputs {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub invoices: Option<Reference>,
}

/// A node can depend only on earlier nodes.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Operation {
    pub id: String,
    pub intent: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<Span>,
    #[serde(default)]
    pub parameters: Parameters,
    #[serde(default)]
    pub inputs: Inputs,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default)]
    pub constraints: Constraints,
}

/// Restrictive labels. No approval or permission can be supplied.
#[derive(Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Constraints {
    #[serde(default)]
    pub approval_required: bool,
    #[serde(default)]
    pub prohibited: bool,
}

/// A named, typed upstream output.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    pub r#ref: String,
}

/// Section 14 single-intent training record.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Annotation {
    pub text: String,
    pub language: Language,
    pub intent: String,
    pub entities: Parameters,
    #[serde(default)]
    pub ambiguity: Vec<String>,
    #[serde(default)]
    pub constraints: Constraints,
}
