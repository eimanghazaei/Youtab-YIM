use super::{conversation, reader, Run};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::io::Read;
use yim::{
    corpus::{massive, Corpus, Example},
    mlm::Sample,
    text::normalized,
    unigram::Unigram,
};

fn held(row: &Example) -> bool {
    matches!(row.scenario.as_str(), "weather" | "transport" | "lists")
}

fn prepare(all: &mut [Corpus]) -> Run<()> {
    if all.len() != 3 {
        return Err("language coverage".into());
    }
    let mut drop = HashSet::new();
    for corpus in all.iter() {
        let mut seen = HashSet::new();
        for row in corpus.train.iter().chain(&corpus.dev) {
            let text = normalized(&row.text);
            let key = text.split_whitespace().collect::<Vec<_>>().join(" ");
            if key.is_empty()
                || key.len() > 512
                || key.chars().any(|c| c.is_control() || c == '�')
                || !seen.insert(key)
            {
                drop.insert(row.id.clone());
            }
        }
    }
    for corpus in all.iter_mut() {
        corpus.train.retain(|r| !held(r) && !drop.contains(&r.id));
        corpus.dev.retain(|r| held(r) && !drop.contains(&r.id));
        corpus.train.sort_by(|a, b| a.id.cmp(&b.id));
        corpus.dev.sort_by(|a, b| a.id.cmp(&b.id));
    }
    for pair in all.windows(2) {
        let keys = |c: &Corpus| {
            c.train
                .iter()
                .chain(&c.dev)
                .map(|r| (r.id.clone(), r.scenario.clone()))
                .collect::<Vec<_>>()
        };
        if keys(&pair[0]) != keys(&pair[1]) || pair[0].train.len() != pair[1].train.len() {
            return Err("parallel alignment".into());
        }
    }
    Ok(())
}

fn next(seed: &mut u64) -> usize {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 32) as usize
}

fn sample(r: &Example, vocab: &Unigram, seed: &mut u64) -> Run<Option<Sample>> {
    let tokens = vocab.encode(&r.text)?;
    if tokens.len() > 64 {
        return Ok(None);
    }
    let mut eligible: Vec<_> = tokens
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            r.text.as_bytes()[t.original.clone()]
                .iter()
                .any(|b| !b.is_ascii_whitespace())
        })
        .map(|(i, _)| i)
        .collect();
    if eligible.is_empty() {
        return Ok(None);
    }
    for i in (1..eligible.len()).rev() {
        eligible.swap(i, next(seed) % (i + 1));
    }
    eligible.truncate(((eligible.len() * 15 + 50) / 100).clamp(1, 8));
    eligible.sort_unstable();
    Ok(Some(Sample {
        ids: tokens.into_iter().map(|t| t.id).collect(),
        positions: eligible,
    }))
}

fn samples(all: &[Corpus], vocab: &Unigram, dev: bool, seed: u64) -> Run<Vec<Vec<Sample>>> {
    let mut state = seed;
    let mut sets: Vec<Vec<_>> = (0..all.len()).map(|_| Vec::new()).collect();
    let rows = if dev {
        all[0].dev.len()
    } else {
        all[0].train.len()
    };
    for i in 0..rows {
        let mut group = Vec::new();
        for c in all {
            let row = if dev { &c.dev[i] } else { &c.train[i] };
            if let Some(s) = sample(row, vocab, &mut state)? {
                group.push(s);
            }
        }
        if group.len() == all.len() {
            for (dest, s) in sets.iter_mut().zip(group) {
                dest.push(s);
            }
        }
    }
    if sets[0].is_empty() {
        return Err("empty data".into());
    }
    Ok(sets)
}

const DATA: [(&str, &str); 3] = [
    (
        "fa",
        "3d2abb70aaa2853725e543e8387ee0324feaa202fb0dac766da38f13ec0447d2",
    ),
    (
        "nl",
        "051975ca3e8c2a5ec8dabf9b1143c015860e974a32ea8e4b47e640f72697de32",
    ),
    (
        "en",
        "09136af3c1a46f79fca7a16d7c8033412e8e616216184d236f28495d80bcf3c5",
    ),
];

pub const STEPS: usize = 250_000;
pub struct Mix {
    general: Vec<Vec<Example>>,
    public: Vec<Vec<String>>,
    speech: Vec<Sample>,
    pub dev: Vec<Vec<Sample>>,
    pub informal: Vec<Vec<Sample>>,
}

fn key(s: &str) -> String {
    normalized(s)
        .chars()
        .filter(|c| c.is_alphabetic())
        .collect()
}

pub fn load(v: &Unigram) -> Run<Mix> {
    let mut all = massive()?;
    let mut public = vec![];
    for (i, (lang, sha)) in DATA.iter().enumerate() {
        let mut raw = Vec::new();
        reader(&format!("wiki-{lang}.tsv"), 300_000_000)?
            .take(300_000_001)
            .read_to_end(&mut raw)?;
        if format!("{:x}", Sha256::digest(&raw)) != *sha {
            return Err("wiki integrity".into());
        }
        let blocked: HashSet<_> = all[i]
            .dev
            .iter()
            .chain(&all[i].train)
            .map(|r| key(&r.text))
            .collect();
        let mut rows = Vec::new();
        for line in std::str::from_utf8(&raw)?.lines() {
            let (_, text) = line.split_once('\t').ok_or("row")?;
            if !blocked.contains(&key(text)) {
                rows.push(text.to_string());
            }
        }
        let mut seed = 811 + i as u64;
        for j in (1..rows.len()).rev() {
            rows.swap(j, next(&mut seed) % (j + 1));
        }
        if rows.len() < 4 * STEPS {
            return Err("million gate".into());
        }
        rows.truncate(4 * STEPS);
        println!("wiki {lang} unique={}", rows.len());
        public.push(rows);
    }
    prepare(&mut all)?;
    let dev = samples(&all, v, true, 19001)?;
    let chat = conversation::prepare(v)?;
    let general = all.into_iter().map(|c| c.train).collect();
    Ok(Mix {
        general,
        public,
        speech: chat.train,
        dev,
        informal: chat.dev,
    })
}

fn remask(ids: Vec<usize>, space: usize, rng: &mut u64) -> Run<Sample> {
    let mut pos: Vec<_> = ids
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| (t != space).then_some(i))
        .collect();
    if pos.is_empty() {
        return Err("no target".into());
    }
    for j in (1..pos.len()).rev() {
        pos.swap(j, next(rng) % (j + 1));
    }
    pos.truncate(((pos.len() * 15 + 50) / 100).clamp(1, 8));
    pos.sort_unstable();
    Ok(Sample {
        ids,
        positions: pos,
    })
}
impl Mix {
    pub fn batch(&self, lang: usize, step: usize, v: &Unigram) -> Run<Vec<Sample>> {
        if lang >= 3 || step >= STEPS {
            return Err("cursor".into());
        }
        let mut rng = 7_331 + step as u64 * 3 + lang as u64;
        let space = v.encode(" ")?[0].id;
        let mut rows = Vec::new();
        for line in &self.public[lang][step * 4..step * 4 + 4] {
            let pieces = v.encode(line)?;
            let start = next(&mut rng) % (1 + pieces.len().saturating_sub(64));
            let ids = pieces.iter().skip(start).take(64).map(|t| t.id).collect();
            rows.push(remask(ids, space, &mut rng)?);
        }
        for i in 0..2 {
            let set = &self.general[lang];
            let row = &set[(step * 2 + i) % set.len()];
            let ids = v.encode(&row.text)?.iter().take(64).map(|t| t.id).collect();
            rows.push(remask(ids, space, &mut rng)?);
            let index = (step * 2 + i) % (self.speech.len() / 3);
            rows.push(remask(
                self.speech[index * 3 + lang].ids.clone(),
                space,
                &mut rng,
            )?);
        }
        Ok(rows)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reproducible_mask_skips_spaces() {
        let make = || remask(vec![1, 2, 1], 1, &mut 42).unwrap().positions;
        assert_eq!(make(), vec![1]);
        assert!(remask(vec![1], 1, &mut 42).is_err());
    }
}
