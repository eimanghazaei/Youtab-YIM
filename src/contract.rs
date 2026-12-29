//! Input is annotated data. This crate never authorizes or executes actions.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub language: Language,
    pub text: String,
}
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    Fa,
    Nl,
    En,
}
#[derive(Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Understood,
    NeedsClarification,
    UnknownIntent,
    UnsupportedCapability,
    ConflictingConstraints,
    InsufficientContext,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticIr {
    pub dsl_version: String,
    pub language: Language,
    pub status: Status,
    pub operations: Vec<Operation>,
    #[serde(default)]
    pub unresolved: Vec<Missing>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Missing {
    pub operation: String,
    pub field: String,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Operation {
    pub id: String,
    pub intent: String,
    #[serde(default)]
    pub parameters: BTreeMap<String, String>,
    #[serde(default)]
    pub inputs: BTreeMap<String, Reference>,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default)]
    pub constraints: Constraints,
}
#[derive(Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Constraints {
    #[serde(default)]
    pub approval_required: bool,
    #[serde(default)]
    pub prohibited: bool,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    pub r#ref: String,
}
