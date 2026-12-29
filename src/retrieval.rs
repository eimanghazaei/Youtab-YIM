//! Version-bound lexical and dense retrieval with reciprocal rank fusion.
use crate::text::{normalized, spans};
use std::collections::{BTreeMap, HashSet};

/// A finite vector normalized once for exact cosine search.
#[derive(Clone)]
pub struct Embedding([f32; 512]);
impl Embedding {
    /// Validate dimensions and finite norm. No shared semantic training is implied.
    pub fn new(data: &[f32]) -> Result<Self, &'static str> {
        let mut v: [f32; 512] = data.try_into().map_err(|_| "embedding shape")?;
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if !norm.is_finite() || norm <= f32::EPSILON {
            return Err("embedding norm");
        }
        for x in &mut v {
            *x /= norm
        }
        Ok(Self(v))
    }
    /// Cosine similarity of two normalized projections.
    pub fn cosine(&self, rhs: &Self) -> f32 {
        self.0
            .iter()
            .zip(&rhs.0)
            .map(|(x, y)| x * y)
            .sum::<f32>()
            .clamp(-1., 1.)
    }
    /// Equal-weight fusion for nonconflicting inputs.
    pub fn fuse(&self, rhs: &Self) -> Result<Self, &'static str> {
        let fused: [f32; 512] = std::array::from_fn(|i| self.0[i] + rhs.0[i]);
        Self::new(&fused)
    }
}

fn words(text: &str) -> Result<Vec<String>, &'static str> {
    if text.len() > 4096 {
        return Err("query limit");
    }
    let tokens: Vec<_> = spans(text)?
        .into_iter()
        .map(|span| &text[span])
        .filter(|s| s.chars().any(char::is_alphanumeric))
        .map(normalized)
        .collect();
    if tokens.is_empty() || tokens.len() > 128 {
        return Err("term limit");
    }
    Ok(tokens)
}
struct Document {
    id: String,
    embedding: Embedding,
    counts: BTreeMap<String, u32>,
    length: usize,
}
/// A bounded catalog. Its results cannot be dispatched as operations.
pub struct Index {
    version: String,
    documents: Vec<Document>,
    terms: BTreeMap<String, u32>,
    length: usize,
}
/// Visible scores for analysis. A ranking does not grant authorization.
pub struct Hit<'a> {
    pub id: &'a str,
    pub lexical: f32,
    pub cosine: f32,
    pub fused: f32,
}
impl Index {
    /// Compatibility key and size checked before activating an index.
    pub(crate) fn matches(&self, revision: &str) -> bool {
        self.version == revision && !self.documents.is_empty()
    }
    /// Bind one index to an encoder, tokenizer and schema revision.
    pub fn new(version: &str) -> Result<Self, &'static str> {
        if version.trim().is_empty() || version.len() > 128 {
            return Err("index version");
        }
        Ok(Self {
            version: version.into(),
            documents: vec![],
            terms: BTreeMap::new(),
            length: 0,
        })
    }
    /// Register a named capability description and its corresponding vector.
    pub fn insert(
        &mut self,
        id: &str,
        text: &str,
        embedding: Embedding,
    ) -> Result<(), &'static str> {
        if id.is_empty()
            || id.len() > 96
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_'))
            || self.documents.len() >= 1000
            || self.documents.iter().any(|d| d.id == id)
        {
            return Err("capability id or limit");
        }
        let tokens = words(text)?;
        let length = tokens.len();
        let mut counts = BTreeMap::new();
        for token in tokens {
            *counts.entry(token).or_default() += 1
        }
        for term in counts.keys() {
            *self.terms.entry(term.clone()).or_default() += 1
        }
        self.length += length;
        self.documents.push(Document {
            id: id.into(),
            embedding,
            counts,
            length,
        });
        Ok(())
    }
    /// Return at most five candidates. Unrelated lexical and vector queries abstain.
    pub fn search(
        &self,
        version: &str,
        text: &str,
        query: &Embedding,
    ) -> Result<Vec<Hit<'_>>, &'static str> {
        if version != self.version {
            return Err("incompatible index");
        }
        let terms: HashSet<_> = words(text)?.into_iter().collect();
        let n = self.documents.len() as f32;
        if n == 0. {
            return Ok(vec![]);
        }
        let avg = self.length as f32 / n;
        let mut hits = Vec::new();
        for d in &self.documents {
            let mut lexical = 0.;
            for (term, &count) in &d.counts {
                if !terms.contains(term) {
                    continue;
                }
                let freq = self.terms[term] as f32;
                let idf = ((n + 1.) / (freq + 0.5)).ln();
                let tf = count as f32;
                lexical += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * d.length as f32 / avg));
            }
            let cosine = query.cosine(&d.embedding);
            if lexical > 0. || cosine >= 0.3 {
                hits.push(Hit {
                    id: &d.id,
                    cosine,
                    lexical,
                    fused: 0.,
                })
            }
        }
        for dense in [true, false] {
            let score = |hit: &Hit<'_>| if dense { hit.cosine } else { hit.lexical };
            hits.sort_by(|a, b| score(b).total_cmp(&score(a)).then(a.id.cmp(b.id)));
            let mut last = None;
            let mut rank = 0;
            for (i, h) in hits.iter_mut().enumerate() {
                if score(h) <= 0. {
                    continue;
                }
                if last != Some(score(h)) {
                    rank = i + 1;
                    last = Some(score(h))
                }
                h.fused += 1. / (60 + rank) as f32;
            }
        }
        hits.sort_by(|a, b| b.fused.total_cmp(&a.fused).then(a.id.cmp(b.id)));
        hits.truncate(5);
        Ok(hits)
    }
}
