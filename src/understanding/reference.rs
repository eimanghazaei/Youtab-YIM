//! Local, read-only nearest-example and token-context lookup. No parameter updates.
use super::{evidence, understand, words, Analyzer, Evidence, Frame, Language, Mode, Word};
use crate::resources::read_verified;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

type Checked<T> = Result<T, &'static str>;
type Counts = BTreeMap<String, u32>;

#[derive(Deserialize)]
struct Identity {
    partition: String,
    locale: String,
}
#[derive(Deserialize)]
struct Annotated {
    intent: String,
    utt: String,
    annot_utt: String,
}

/// A context lookup restricted to pinned MASSIVE train partitions.
pub struct Reference {
    model: Analyzer,
    index: Index,
}

#[derive(Default)]
struct Index {
    roles: BTreeMap<String, Counts>,
    postings: BTreeMap<String, Vec<usize>>,
    labels: Vec<String>,
    norms: Vec<f32>,
}

fn tags(row: &Annotated) -> Option<(Vec<Word>, Vec<String>)> {
    let mut surface = String::new();
    let mut spans = Vec::new();
    let mut rest = row.annot_utt.as_str();
    while let Some((prefix, tail)) = rest.split_once('[') {
        let (field, after) = tail.split_once(']')?;
        let (kind, value) = field.split_once(':')?;
        if value.contains('[') || value.trim().is_empty() || kind.trim().is_empty() {
            return None;
        }
        surface.push_str(prefix);
        let start = surface.len();
        surface.push_str(value.trim());
        spans.push((start, surface.len(), kind.trim()));
        rest = after;
    }
    surface.push_str(rest);
    if surface != row.utt {
        return None;
    }
    let tokens = words(&surface).ok()?;
    let mut labels = vec![String::new(); tokens.len()];
    for (a, b, kind) in spans {
        let mut first = true;
        for (i, w) in tokens.iter().enumerate() {
            if w.start >= b || w.end <= a {
                continue;
            }
            if w.start < a || w.end > b {
                return None;
            }
            labels[i] = format!("{}-{kind}", if first { "B" } else { "I" });
            first = false;
        }
    }
    Some((tokens, labels))
}

// Include both the surrounding context for unseen values and the word itself.
// An empty label votes against treating an ordinary word as a field.
fn keys(intent: &str, w: &[Word], i: usize) -> [(String, f32); 8] {
    let word = &w[i].key;
    let left = if i == 0 { "^" } else { w[i - 1].key.as_str() };
    let right = w.get(i + 1).map_or("$", |t| t.key.as_str());
    [
        (format!("W {word}"), 1.),
        (format!("W {intent} {word}"), 3.),
        (format!("L {intent} {left}"), 1.),
        (format!("R {intent} {right}"), 1.),
        (format!("C {intent} {left} {right}"), 3.),
        (format!("P {intent} {left} {word}"), 3.),
        (format!("N {intent} {word} {right}"), 3.),
        (
            format!(
                "S {intent} {}",
                word.chars().rev().take(3).collect::<String>()
            ),
            0.5,
        ),
    ]
}

fn terms(w: &[Word]) -> BTreeSet<String> {
    w.iter()
        .map(|t| t.key.clone())
        .chain(w.windows(2).map(|p| format!("{} {}", p[0].key, p[1].key)))
        .collect()
}

impl Index {
    fn insert(&mut self, row: Annotated) {
        let Some((w, labels)) = tags(&row) else {
            return;
        };
        let row_id = self.labels.len();
        for term in terms(&w) {
            self.postings.entry(term).or_default().push(row_id);
        }
        for (i, label) in labels.iter().enumerate() {
            for (key, _) in keys(&row.intent, &w, i) {
                *self
                    .roles
                    .entry(key)
                    .or_default()
                    .entry(label.clone())
                    .or_default() += 1;
            }
        }
        self.labels.push(row.intent);
    }

    fn idf_squared(&self, n: usize) -> f32 {
        (((1 + self.labels.len()) as f32 / (1 + n) as f32).ln() + 1.).powi(2)
    }

    fn finish(&mut self) {
        let mut sums = vec![0.; self.labels.len()];
        for ids in self.postings.values() {
            let v = self.idf_squared(ids.len());
            for &i in ids {
                sums[i] += v;
            }
        }
        self.norms = sums.into_iter().map(f32::sqrt).collect();
    }

    fn votes(&self, w: &[Word]) -> BTreeMap<&str, f32> {
        let mut scores = vec![0.; self.labels.len()];
        let mut q = 0.;
        for term in terms(w) {
            let rows = self.postings.get(&term).map_or(&[][..], Vec::as_slice);
            let weight = self.idf_squared(rows.len());
            q += weight;
            for &i in rows {
                scores[i] += weight;
            }
        }
        let mut matches: Vec<_> = scores
            .into_iter()
            .enumerate()
            .filter(|(_, s)| *s > 0.)
            .map(|(i, s)| (i, s / (self.norms[i] * q.sqrt())))
            .collect();
        matches.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut votes = BTreeMap::new();
        for (i, s) in matches.into_iter().take(7) {
            *votes.entry(self.labels[i].as_str()).or_default() += s.powi(3);
        }
        votes
    }

    fn details(&self, text: &str, w: &[Word], intent: &str) -> Vec<Evidence> {
        let mut result: Vec<Evidence> = vec![];
        let mut last = None;
        for i in 0..w.len() {
            let mut votes: BTreeMap<&str, f32> = BTreeMap::new();
            for (key, scale) in keys(intent, w, i) {
                if let Some(counts) = self.roles.get(&key) {
                    let total = counts.values().sum::<u32>() as f32;
                    for (label, n) in counts {
                        *votes.entry(label.as_str()).or_default() +=
                            scale * (*n as f32) / (total + 1.);
                    }
                }
            }
            let best = votes
                .into_iter()
                .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(a.0)));
            let Some((prefix, kind)) = best.and_then(|(label, _)| label.split_once('-')) else {
                last = None;
                continue;
            };
            if prefix == "I" && last == Some(kind) {
                if let Some(d) = result.last_mut() {
                    d.end = w[i].end;
                    d.raw = text[d.start..d.end].to_string();
                    continue;
                }
            }
            result.push(evidence(text, &w[i..=i], kind));
            last = Some(kind);
        }
        result
    }
}

impl Reference {
    /// Construct a temporary index from verified training annotations only.
    pub fn open(lang: Language) -> Checked<Self> {
        let model = Analyzer::open(lang)?;
        let (locale, digest) = match lang {
            Language::Fa => (
                "fa-IR",
                "5411b776cda6bd1d6e554263f953599e9d1cc23e23a4c94d43d1836ddccb88c1",
            ),
            Language::Nl => (
                "nl-NL",
                "5e9082181a82c22e3ed4d27117a4cbefe83c2b878659e9e8db93e07f33e21bfb",
            ),
            Language::En => (
                "en-US",
                "c70f75c6a543a26e249ec383df67733ad9b1066f6c0406c2e04a3f03356e407e",
            ),
        };
        let raw = read_verified(
            &format!("MASSIVE/1.1/data/{locale}.jsonl"),
            16 << 20,
            digest,
        )?;
        let mut index = Index::default();
        for line in raw.split(|b| *b == b'\n').filter(|l| !l.is_empty()) {
            let id: Identity = serde_json::from_slice(line).map_err(|_| "identity")?;
            if id.locale != locale {
                return Err("locale");
            }
            match id.partition.as_str() {
                "train" => index.insert(serde_json::from_slice(line).map_err(|_| "annotation")?),
                "dev" | "test" => continue,
                _ => return Err("partition"),
            }
        }
        if !(10000..=11514).contains(&index.labels.len()) {
            return Err("reference coverage");
        }
        index.finish();
        Ok(Self { model, index })
    }

    /// Rerank only existing candidates. Disable retrieval to isolate slot lookup.
    pub fn parse(&self, text: &str, rerank: bool) -> Checked<Vec<Frame>> {
        self.resolve(text, rerank, true)
    }

    /// Diagnostic ablation on the closed label set. Only replace returned details.
    pub fn fields_only(&self, text: &str) -> Checked<Vec<Frame>> {
        self.resolve(text, false, false)
    }

    fn resolve(&self, text: &str, rerank: bool, guardrails: bool) -> Checked<Vec<Frame>> {
        let mut frames = self.model.parse(text, false)?;
        let rules = understand(text, self.model.language(), Mode::Context)?;
        for (f, guard) in frames.iter_mut().zip(rules) {
            if guardrails
                && guard
                    .ranking
                    .first()
                    .is_some_and(|p| p.intent.starts_with("payment."))
            {
                *f = guard;
                continue;
            }
            let mut w = words(&f.clause.raw)?;
            for token in &mut w {
                token.start += f.clause.start;
                token.end += f.clause.start;
            }
            if rerank {
                let votes = self.index.votes(&w);
                let mut z = 1.;
                for h in &mut f.ranking {
                    let extra = votes.get(h.intent.as_str()).copied().unwrap_or_default();
                    z += h.confidence * extra;
                    h.confidence *= 1. + extra;
                }
                for h in &mut f.ranking {
                    h.confidence /= z;
                }
                f.ranking
                    .sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
            }
            let Some(best) = f.ranking.first() else {
                return Err("missing intent");
            };
            if guardrails {
                let tied = matches!(&guard.ranking[..],[a,b,..] if a.confidence==b.confidence);
                let opposed = (super::has(&w, "on aan روشن") && super::has(&w, "off uit خاموش"))
                    || (super::has(&w, "up louder harder بلند")
                        && super::has(&w, "down quieter zachter کم"));
                f.clarify =
                    guard.prohibitions.len() > 1 || tied || opposed || best.confidence <= 1. / 60.;
            }
            f.details = self.index.details(text, &w, &best.intent);
        }
        Ok(frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roles_preserve_occurrences_and_multitoken_spans() {
        let mut index = Index::default();
        let data = Annotated {
            intent: "sample".into(),
            utt: "lake by Lake Erie".into(),
            annot_utt: "lake by [place : Lake Erie]".into(),
        };
        let w = words(&data.utt).unwrap();
        index.insert(data);
        index.finish();
        let result = index.details("lake by Lake Erie", &w, "sample");
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].raw, "Lake Erie");
        assert_eq!(result[0].start, 8);
        assert_eq!(index.votes(&w).keys().collect::<Vec<_>>(), vec![&"sample"]);
        assert!(index.votes(&words("zzz").unwrap()).is_empty());
    }
    #[test]
    fn mismatched_annotations_excluded() {
        let mut idx = Index::default();
        idx.insert(Annotated {
            intent: "sample".into(),
            utt: "a".into(),
            annot_utt: "[value : b]".into(),
        });
        assert!(idx.labels.is_empty());
    }
}
