//! Shared Unigram segmentation with original byte offsets and byte fallback.
//! Model IDs 0..255 are literal bytes, 256 is reserved for masking.
use crate::text::spans;
use serde::Serialize;
use std::{collections::BTreeMap, ops::Range};

const FIRST: usize = 257;
const LENGTH: usize = 12;
type Checked<T> = Result<T, &'static str>;

/// Unigram token. Byte fallback covers individual bytes, so slice the
/// original byte buffer, not a UTF-8 str, when recovering original values.
#[derive(Debug, PartialEq)]
pub struct Token {
    pub id: usize,
    pub original: Range<usize>,
}

/// Fitted log probabilities in stable ID order.
#[derive(Serialize)]
pub struct Unigram {
    lookup: BTreeMap<String, usize>,
    logp: Vec<f32>,
}

fn fold(text: &str) -> String {
    // Both substitutions preserve UTF-8 lengths. Case and digits are untouched.
    text.replace('ي', "ی").replace('ك', "ک")
}

fn boundaries(text: &str) -> Vec<usize> {
    text.char_indices()
        .map(|(i, _)| i)
        .chain([text.len()])
        .collect()
}

fn log_add(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

fn probabilities(counts: &[f32]) -> Vec<f32> {
    let total = counts.iter().sum::<f32>();
    counts.iter().map(|v| (v / total).ln()).collect()
}

impl Unigram {
    /// Recover a local vocabulary using a digest from trusted experiment records.
    pub fn restore(bytes: &[u8], digest: [u8; 32]) -> Checked<Self> {
        use sha2::{Digest, Sha256};
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Saved {
            lookup: BTreeMap<String, usize>,
            logp: Vec<f32>,
        }
        if bytes.len() > 4 << 20 || Sha256::digest(bytes)[..] != digest {
            return Err("untrusted vocabulary");
        }
        let Saved { lookup, logp } =
            serde_json::from_slice(bytes).map_err(|_| "vocabulary schema")?;
        if logp.is_empty()
            || logp.len() > 32768 - FIRST
            || lookup.len() != logp.len()
            || logp.iter().any(|v| !v.is_finite() || *v > 0.)
            || (logp.iter().map(|v| v.exp()).sum::<f32>() - 1.).abs() > 0.001
        {
            return Err("vocabulary probabilities");
        }
        let mut seen = vec![false; logp.len()];
        for (word, &id) in &lookup {
            if word.is_empty() || word.chars().count() > LENGTH || id >= seen.len() || seen[id] {
                return Err("vocabulary indices");
            }
            seen[id] = true;
        }
        Ok(Self { lookup, logp })
    }

    /// Train only on the supplied training iterator. Count within span boundaries,
    /// then re-estimate the segmentation distribution by forward-backward EM.
    pub fn fit<'a>(texts: impl Iterator<Item = &'a str>, capacity: usize) -> Checked<Self> {
        if !(512..=32768).contains(&capacity) {
            return Err("vocabulary budget");
        }
        let mut words = BTreeMap::new();
        let mut bytes = 0;
        for text in texts {
            bytes += text.len();
            if bytes > 16_000_000 {
                return Err("training byte budget");
            }
            for span in spans(text)? {
                if span.len() > 512 {
                    return Err("training span");
                }
                *words.entry(fold(&text[span])).or_insert(0u32) += 1;
            }
        }
        if words.is_empty() {
            return Err("empty vocabulary");
        }
        let mut counts = BTreeMap::new();
        for (word, n) in &words {
            let bounds = boundaries(word);
            for (i, &from) in bounds.iter().enumerate() {
                for &to in bounds.iter().skip(i + 1).take(LENGTH) {
                    *counts.entry(&word[from..to]).or_insert(0u32) += n;
                    if counts.len() > 1_000_000 {
                        return Err("candidate budget");
                    }
                }
            }
        }
        let mut candidates: Vec<_> = counts
            .into_iter()
            .filter(|(s, n)| *n >= 2 || s.chars().count() == 1)
            .collect();
        candidates.sort_by_key(|(s, n)| (s.chars().count() != 1, std::cmp::Reverse(*n)));
        candidates.truncate(capacity - FIRST);
        let mut lookup = BTreeMap::new();
        let mut initial = Vec::new();
        for (s, n) in candidates {
            lookup.insert(s.to_owned(), initial.len());
            initial.push(n as f32);
        }
        let mut model = Self {
            lookup,
            logp: probabilities(&initial),
        };
        for _ in 0..5 {
            let mut posterior = vec![0.01; initial.len()];
            for (word, n) in &words {
                model.expectation(word, *n as f32, &mut posterior)?;
            }
            model.logp = probabilities(&posterior);
        }
        Ok(model)
    }
    fn expectation(&self, word: &str, n: f32, counts: &mut [f32]) -> Checked<()> {
        let bounds = boundaries(word);
        let last = bounds.len() - 1;
        let mut forward = vec![f32::NEG_INFINITY; last + 1];
        forward[0] = 0.;
        let mut edges = Vec::new();
        for i in 0..last {
            for j in i + 1..=(i + LENGTH).min(last) {
                if let Some(&id) = self.lookup.get(&word[bounds[i]..bounds[j]]) {
                    forward[j] = log_add(forward[j], forward[i] + self.logp[id]);
                    edges.push((i, j, id));
                }
            }
        }
        if !forward[last].is_finite() {
            return Err("alphabet exceeds vocabulary");
        }
        let mut back = vec![f32::NEG_INFINITY; last + 1];
        back[last] = 0.;
        for &(i, j, id) in edges.iter().rev() {
            let score = self.logp[id] + back[j];
            back[i] = log_add(back[i], score);
            counts[id] += n * (forward[i] + score - forward[last]).exp();
        }
        Ok(())
    }
    /// Vocabulary including all literal bytes and the mask symbol.
    pub fn size(&self) -> usize {
        self.logp.len() + FIRST
    }

    /// Best path through the learned lattice. Unknown Unicode scalars are
    /// emitted byte by byte, never collapsed to a single unknown ID.
    pub fn encode(&self, text: &str) -> Checked<Vec<Token>> {
        let mut output = Vec::new();
        for span in spans(text)? {
            let word = fold(&text[span.clone()]);
            let bounds = boundaries(&word);
            let mut best = vec![(f32::NEG_INFINITY, 0, None); bounds.len()];
            best[0].0 = 0.;
            for i in 0..bounds.len() - 1 {
                for j in i + 1..=(i + LENGTH).min(bounds.len() - 1) {
                    let id = self.lookup.get(&word[bounds[i]..bounds[j]]).copied();
                    if id.is_none() && j != i + 1 {
                        continue;
                    }
                    let score = best[i].0 + id.map_or(-50., |k| self.logp[k]);
                    if score > best[j].0 {
                        best[j] = (score, i, id);
                    }
                }
            }
            let start = output.len();
            let mut end = bounds.len() - 1;
            while end > 0 {
                let (_, i, id) = best[end];
                let range = span.start + bounds[i]..span.start + bounds[end];
                if let Some(k) = id {
                    output.push(Token {
                        id: FIRST + k,
                        original: range,
                    });
                } else {
                    for offset in range.rev() {
                        output.push(Token {
                            id: text.as_bytes()[offset] as usize,
                            original: offset..offset + 1,
                        });
                    }
                }
                end = i;
            }
            output[start..].reverse();
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vocabulary_integrity() {
        use sha2::{Digest, Sha256};
        let model = Unigram::fit(["hello world", "hello"].into_iter(), 512).unwrap();
        let bytes = serde_json::to_vec(&model).unwrap();
        let copy = Unigram::restore(&bytes, Sha256::digest(&bytes).into()).unwrap();
        assert_eq!(copy.encode("world"), model.encode("world"));
        assert!(Unigram::restore(&bytes, [0; 32]).is_err());
        let malformed = br#"{"lookup":{"word":9},"logp":[0]}"#;
        assert!(Unigram::restore(malformed, Sha256::digest(malformed).into()).is_err());
    }
    #[test]
    fn original_byte_coverage_and_unknowns() {
        let model = Unigram::fit(
            ["کی می‌روم", "betaal 50", "pay now", "pay now"].into_iter(),
            512,
        )
        .unwrap();
        for text in ["كي می‌روم ۵۰", "€ 50,00", "pay 5.01 🧾"] {
            let output = model.encode(text).unwrap();
            let bytes: Vec<_> = output
                .iter()
                .flat_map(|t| &text.as_bytes()[t.original.clone()])
                .copied()
                .collect();
            assert_eq!(bytes, text.as_bytes());
            assert!(output.iter().all(|t| t.id < model.size() && t.id != 256));
        }
        assert_eq!(model.encode("كي"), model.encode("کی"));
        assert_eq!(model.encode("🧾").unwrap().len(), 4);
        assert!(model.encode("").is_err());
        assert!(Unigram::fit(std::iter::empty(), 512).is_err());
        assert!(Unigram::fit(["pay"].into_iter(), 32769).is_err());
    }
}
