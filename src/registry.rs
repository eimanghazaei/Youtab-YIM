//! The catalog is versioned and compiled into the binary.
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Entry {
    pub id: String,
    pub required: Vec<String>,
    #[serde(default)]
    pub optional: Vec<String>,
    #[serde(default)]
    pub approval: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Catalog {
    pub version: String,
    pub intents: Vec<Entry>,
}

pub(crate) fn load() -> Result<Catalog, &'static str> {
    let catalog: Catalog =
        serde_json::from_str(include_str!("../catalog/v1.json")).map_err(|_| "invalid catalog")?;
    let mut ids = std::collections::HashSet::new();
    if catalog.version != "1.0"
        || catalog.intents.is_empty()
        || catalog
            .intents
            .iter()
            .any(|e| e.id.is_empty() || !ids.insert(&e.id))
    {
        return Err("invalid catalog");
    }
    Ok(catalog)
}
