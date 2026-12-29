//! Atomic, in-process index activation for language-specific retrieval.
use crate::{contract::Language, retrieval::Index};
use std::sync::{Arc, RwLock};

/// Version combination required for a retrieval pack.
#[derive(Clone, Copy)]
pub struct Versions<'a> {
    pub encoder: &'a str,
    pub tokenizer: &'a str,
    pub schema: &'a str,
}
impl Versions<'_> {
    /// Generate an unambiguous key for constructing a compatible index.
    pub fn key(self) -> Result<String, &'static str> {
        if self.schema != "1.0" {
            return Err("unknown schema");
        }
        for part in [self.encoder, self.tokenizer, self.schema] {
            if part.is_empty()
                || part.len() > 40
                || !part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
            {
                return Err("invalid version");
            }
        }
        Ok(format!(
            "{}/{}/{}",
            self.encoder, self.tokenizer, self.schema
        ))
    }
}
/// Immutable index and its encoder, tokenizer and schema binding.
pub struct Pack {
    language: Language,
    key: String,
    index: Index,
}
impl Pack {
    /// Reject empty or incompatible indexes before switching any live readers.
    pub fn new(
        language: Language,
        versions: Versions<'_>,
        index: Index,
    ) -> Result<Self, &'static str> {
        let key = versions.key()?;
        if !index.matches(&key) {
            return Err("incompatible pack");
        }
        Ok(Self {
            language,
            key,
            index,
        })
    }
    /// Borrow the active catalog and the revision needed by its search API.
    pub fn index(&self) -> (&Index, &str) {
        (&self.index, &self.key)
    }
}
struct State {
    current: Arc<Pack>,
    previous: Option<Arc<Pack>>,
}
/// Readers retain their snapshot while a single compatible predecessor is kept.
pub struct Slot(RwLock<State>);
impl Slot {
    /// Open a language slot with one validated retrieval pack.
    pub fn new(pack: Pack) -> Self {
        Self(RwLock::new(State {
            current: Arc::new(pack),
            previous: None,
        }))
    }
    /// Obtain a stable view without keeping a lock during inference.
    pub fn snapshot(&self) -> Result<Arc<Pack>, &'static str> {
        Ok(self.0.read().map_err(|_| "pack lock")?.current.clone())
    }
    /// Install a new revision for this language only.
    pub fn install(&self, pack: Pack) -> Result<(), &'static str> {
        let mut state = self.0.write().map_err(|_| "pack lock")?;
        if state.current.language != pack.language || state.current.key == pack.key {
            return Err("language or revision");
        }
        state.previous = Some(std::mem::replace(&mut state.current, Arc::new(pack)));
        Ok(())
    }
    /// Restore the previous snapshot once, without oscillating between versions.
    pub fn rollback(&self) -> Result<(), &'static str> {
        let mut state = self.0.write().map_err(|_| "pack lock")?;
        state.current = state.previous.take().ok_or("no previous version")?;
        Ok(())
    }
}
