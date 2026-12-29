//! Deterministic local training pool. Never log the sentences or the private vocabulary.
use super::{input, resources::read_verified, Run};
use std::collections::HashSet;
use std::io::Read;
use yim::{corpus::massive, mlm::Sample, text::normalized, unigram::Unigram};

const FILES: [(&str, &str); 4] = [
    (
        "en-fa.fa",
        "ccde6fda54fb7cebb565ab08592f6fdf0382cd81f282843d5656501fc5900782",
    ),
    (
        "en-nl.nl",
        "d5776eeb75a50a0abd2a82b499c0faa39a721bbb4738811f70c6a95845de259f",
    ),
    (
        "en-nl.en",
        "d597764ca3526942852319af0bb5d52f8c8eca7bdfbe36440d8a8f15aeeaaf74",
    ),
    (
        "en-fa.en",
        "2a3089a76234d177ce9d50dad911ebd8cc6702c64c750f38d04f67ca0cc0d308",
    ),
];

fn clean(text: &str, lang: usize) -> bool {
    if text.len() > 440 || !(5..=26).contains(&text.split_whitespace().count()) {
        return false;
    }
    let mut marker = false;
    for word in text.split_whitespace() {
        if word.chars().count() > 32
            || word.chars().any(|c| {
                if c.is_alphabetic() {
                    if lang == 0 {
                        !matches!(c, '\u{0621}'..='\u{06ff}')
                    } else {
                        !matches!(c,'a'..='z'|'A'..='Z'|'\u{00c0}'..='\u{024f}')
                    }
                } else {
                    !"-’'،؛؟.,!?‌".contains(c)
                }
            })
        {
            return false;
        }
        let lower = word
            .trim_matches(|c: char| !c.is_alphabetic())
            .to_lowercase();
        if matches!(
            lower.as_str(),
            "weather"
                | "train"
                | "bus"
                | "taxi"
                | "lists"
                | "shopping"
                | "transport"
                | "list"
                | "flight"
                | "weer"
                | "trein"
                | "lijst"
                | "boodschappen"
                | "هوا"
                | "هواشناسی"
                | "خرید"
                | "قطار"
                | "اتوبوس"
                | "لیست"
                | "فهرست"
                | "پرواز"
        ) {
            return false;
        }
        marker |= match lang {
            0 => matches!(
                lower.as_str(),
                "که" | "در" | "برای" | "از" | "به" | "است" | "بود" | "با" | "یک" | "را"
            ),
            1 => matches!(
                lower.as_str(),
                "het"
                    | "van"
                    | "een"
                    | "werd"
                    | "door"
                    | "zijn"
                    | "voor"
                    | "uit"
                    | "als"
                    | "deze"
                    | "heeft"
                    | "ook"
            ),
            _ => matches!(
                lower.as_str(),
                "the"
                    | "and"
                    | "was"
                    | "has"
                    | "are"
                    | "this"
                    | "which"
                    | "that"
                    | "from"
                    | "with"
                    | "of"
            ),
        };
    }
    marker
}

fn next(seed: &mut u64) -> usize {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 32) as usize
}

fn key(line: &str) -> String {
    normalized(line)
        .chars()
        .filter(|c| c.is_alphabetic())
        .collect()
}

fn sample(v: &Unigram, line: &str, seed: &mut u64) -> Run<Option<Sample>> {
    let t = v.encode(line)?;
    if t.len() > 64 {
        return Ok(None);
    }
    let mut pos: Vec<_> = t
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            line.as_bytes()[p.original.clone()]
                .iter()
                .any(|b| !b.is_ascii_whitespace())
                .then_some(i)
        })
        .collect();
    if pos.is_empty() {
        return Ok(None);
    }
    for i in (1..pos.len()).rev() {
        pos.swap(i, next(seed) % (i + 1));
    }
    pos.truncate(((pos.len() * 15 + 50) / 100).clamp(1, 8));
    pos.sort_unstable();
    Ok(Some(Sample {
        ids: t.iter().map(|p| p.id).collect(),
        positions: pos,
    }))
}

fn private(v: &Unigram, seed: &mut u64, seen: &mut HashSet<String>) -> Run<Vec<Sample>> {
    let mut out = vec![];
    for name in ["session-fa.txt", "phrases-fa.txt"] {
        let mut data = String::new();
        input(name, 4_000_000)?
            .take(4_000_001)
            .read_to_string(&mut data)?;
        let mut words = 0;
        for line in data.lines() {
            // Reject markup and digits even if the private file was replaced.
            if line.len()>4096 || line.chars().any(|c| !matches!(c,' ' | '\u{200c}' | '\u{0621}'..='\u{065f}' | '\u{0670}'..='\u{06d3}')){return Err("unexpected private input".into());}
            if seen.contains(&key(line)) {
                continue;
            }
            let mut group = String::new();
            for word in line.split_whitespace() {
                let combined = if group.is_empty() {
                    word.to_owned()
                } else {
                    format!("{group} {word}")
                };
                if v.encode(&combined)?.len() > 64 {
                    out.push(sample(v, &group, seed)?.ok_or("word length")?);
                    group = word.to_owned();
                } else {
                    group = combined;
                }
                words += 1;
            }
            if !group.is_empty() {
                out.push(sample(v, &group, seed)?.ok_or("word length")?);
            }
        }
        if words == 0 {
            return Err("empty private input".into());
        }
        println!("local words excluding benchmark matches={words}");
    }
    Ok(out)
}

pub struct Data {
    pub train: Vec<Sample>,
    pub dev: Vec<Vec<Sample>>,
    pub private_rows: usize,
}

pub fn prepare(v: &Unigram) -> Run<Data> {
    let mut seed = 7137;
    let mut streams = vec![];
    let mut dev = vec![];
    let mut private_rows = 0;
    let mut limit = 30_000;
    for (lang, c) in massive()?.into_iter().enumerate() {
        let mut seen: HashSet<_> = c.dev.iter().chain(&c.train).map(|r| key(&r.text)).collect();
        let mut eval = vec![];
        let mut eval_seed = 9001;
        for row in &c.dev {
            if matches!(row.scenario.as_str(), "weather" | "transport" | "lists") {
                if let Some(item) = sample(v, &row.text, &mut eval_seed)? {
                    eval.push(item);
                }
            }
        }
        if eval.len() < 64 {
            return Err("evaluation coverage".into());
        }
        dev.push(eval);
        let mut rows = if lang == 0 {
            private(v, &mut seed, &mut seen)?
        } else {
            vec![]
        };
        private_rows += rows.len();
        if lang == 0 && private_rows == 0 {
            return Err("no private rows".into());
        }
        let mut pool = vec![];
        // Sample without replacement after filtering against MASSIVE.
        for &(file, sha) in &FILES[lang..if lang == 2 { 4 } else { lang + 1 }] {
            let bytes = read_verified(&format!("Wikimedia/wikimedia.{file}"), 130_000_000, sha)?;
            for line in std::str::from_utf8(&bytes)?.lines() {
                for s in line.split_inclusive(['.', '!', '?', '؟']).map(str::trim) {
                    if clean(s, lang) && seen.insert(key(s)) {
                        pool.push(s.to_owned());
                    }
                }
            }
        }
        for i in (1..pool.len()).rev() {
            pool.swap(i, next(&mut seed) % (i + 1));
        }
        let mut words = 0;
        let mut distinct = HashSet::new();
        for line in &pool {
            if rows.len() == limit {
                break;
            }
            if let Some(item) = sample(v, line, &mut seed)? {
                rows.push(item);
                for w in line.split_whitespace() {
                    words += 1;
                    distinct.insert(key(w));
                }
            }
        }
        println!(
            "{} pool={} selected={} public_words={} public_types={}",
            c.language,
            pool.len(),
            rows.len(),
            words,
            distinct.len()
        );
        if rows.len() < 5001 || private_rows > 5000 {
            return Err("training coverage".into());
        }
        limit = rows.len();
        streams.push(rows.into_iter());
    }
    let size = streams.iter().map(|s| s.len()).min().ok_or("empty")?;
    let mut train = Vec::with_capacity(size * 3);
    for _ in 0..size {
        for s in &mut streams {
            train.push(s.next().ok_or("stream exhausted")?);
        }
    }
    Ok(Data {
        train,
        dev,
        private_rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn real_language_only() {
        assert!(clean("در این شهر یک دانشگاه وجود دارد.", 0));
        assert!(clean("Het gebouw staat in de stad.", 1));
        assert!(clean("The university was built in this city.", 2));
        assert!(!clean("The university was built in this city.", 1));
        assert!(!clean("The weather is cold today.", 2));
        assert!(!clean("The public link is https://example.com", 2));
        assert!(!clean("The value is five or 1234", 2));
    }
}
