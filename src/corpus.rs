//! Version-bound MASSIVE 1.1 development data. The test split is never emitted.
use crate::{resources::read_verified, text::normalized};
use serde::Deserialize;
use std::collections::{BTreeMap, HashSet};

/// One labeled utterance with its parallel family identifier.
pub struct Example {
    pub scenario: String,
    pub id: String,
    pub text: String,
    pub label: String,
}
/// An aligned train/development split for the three target languages.
pub struct Corpus {
    pub language: &'static str,
    pub train: Vec<Example>,
    pub dev: Vec<Example>,
}

#[derive(Deserialize)]
struct Identity {
    locale: String,
    id: String,
    partition: String,
}
#[derive(Deserialize)]
struct Record {
    scenario: String,
    utt: String,
    intent: String,
}

fn parse(locale: &'static str, data: &[u8]) -> Result<Corpus, &'static str> {
    let mut result = Corpus {
        language: locale,
        train: Vec::new(),
        dev: Vec::new(),
    };
    let mut ids = HashSet::new();
    for line in data.split(|&v| v == b'\n').filter(|l| !l.is_empty()) {
        if line.len() > 65536 {
            return Err("row limit");
        }
        let row: Identity = serde_json::from_slice(line).map_err(|_| "invalid corpus identity")?;
        if row.locale != locale || row.id.is_empty() || !ids.insert(row.id.clone()) {
            return Err("duplicate or misrouted id");
        }
        let split = match row.partition.as_str() {
            "test" => continue,
            "train" => &mut result.train,
            "dev" => &mut result.dev,
            _ => return Err("unknown partition"),
        };
        let values: Record = serde_json::from_slice(line).map_err(|_| "invalid record")?;
        if values.intent.trim().is_empty() || values.scenario.trim().is_empty() {
            return Err("missing label");
        }
        split.push(Example {
            scenario: values.scenario,
            id: row.id,
            text: values.utt,
            label: values.intent,
        });
    }
    Ok(result)
}

fn family_key(text: &str) -> String {
    normalized(text)
        .chars()
        .filter(|c| c.is_alphabetic())
        .collect()
}

fn separate(all: &mut [Corpus]) -> Result<(), &'static str> {
    let mut partitions = None;
    let mut exclude = HashSet::new();
    for corpus in all.iter() {
        let mapping: BTreeMap<_, _> = corpus
            .train
            .iter()
            .map(|r| (&r.id, true))
            .chain(corpus.dev.iter().map(|r| (&r.id, false)))
            .collect();
        if partitions.as_ref().is_some_and(|p| p != &mapping) {
            return Err("parallel split leakage");
        }
        partitions = Some(mapping);
        let mut known = HashSet::new();
        for row in &corpus.train {
            let key = family_key(&row.text);
            if key.is_empty() {
                exclude.insert(row.id.clone());
            }
            known.insert(key);
        }
        for row in &corpus.dev {
            let key = family_key(&row.text);
            if key.is_empty() || known.contains(&key) {
                exclude.insert(row.id.clone());
            }
        }
    }
    for corpus in all.iter_mut() {
        corpus.train.retain(|r| !exclude.contains(&r.id));
        corpus.dev.retain(|r| !exclude.contains(&r.id));
    }
    Ok(())
}

/// Load only the pinned CC BY 4.0 text files. Remove cross-split normalized
/// matches in all translations together. Paraphrases require further annotation.
pub fn massive() -> Result<Vec<Corpus>, &'static str> {
    let mut all = Vec::new();
    for (locale, digest) in [
        (
            "fa-IR",
            "5411b776cda6bd1d6e554263f953599e9d1cc23e23a4c94d43d1836ddccb88c1",
        ),
        (
            "nl-NL",
            "5e9082181a82c22e3ed4d27117a4cbefe83c2b878659e9e8db93e07f33e21bfb",
        ),
        (
            "en-US",
            "c70f75c6a543a26e249ec383df67733ad9b1066f6c0406c2e04a3f03356e407e",
        ),
    ] {
        let data = read_verified(
            &format!("MASSIVE/1.1/data/{locale}.jsonl"),
            16 << 20,
            digest,
        )?;
        let corpus = parse(locale, &data)?;
        if corpus.train.len() != 11514 || corpus.dev.len() != 2033 {
            return Err("split count");
        }
        all.push(corpus);
    }
    separate(&mut all)?;
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn splits_drop_test_and_reject_duplicate_ids() {
        let data = br#"{"locale":"fa","partition":"test","id":"a"}
{"locale":"fa","partition":"train","id":"b","utt":"go 1","intent":"a","scenario":"s"}
{"locale":"fa","partition":"dev","id":"c","utt":"GO 2","intent":"a","scenario":"s"}"#;
        let mut c = parse("fa", data).unwrap();
        assert_eq!((c.train.len(), c.dev.len()), (1, 1));
        assert!(parse("nl", data).is_err());
        let mut other = parse("fa", data).unwrap();
        other.dev[0].id = "d".into();
        assert!(separate(&mut [parse("fa", data).unwrap(), other]).is_err());
        separate(std::slice::from_mut(&mut c)).unwrap();
        assert!(c.dev.is_empty());
        assert!(parse("fa", &[data.as_slice(), b"\n", data.as_slice()].concat()).is_err());
    }
}
