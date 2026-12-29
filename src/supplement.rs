//! Local Tatoeba 2026-12-26 exports. Only training data. The owner and
//! language profile identify eligible material, never feature or target IDs.
use crate::{
    corpus::{Corpus, Example},
    resources::read_verified,
    text::normalized,
};
use std::collections::{BTreeMap, HashSet};

const SOURCES: [(&str, &str, &str, &str); 3] = [
    (
        "fa-IR",
        "pes",
        "e389b3e67ec27aebcaa978abe28f217072b831efc05007596735a2abf3d49f3b",
        "d1d15dc58f22ab7a4314c3586754db81ff4dc5bff53700edd948efc17325f639",
    ),
    (
        "nl-NL",
        "nld",
        "fac81cd0e1168a95e4d45636447121345ea7be971365264d8446b9c8fc26d4ba",
        "2d53d223c7b6cc4bf93a51064c9706cf43da2af4f0a663a6a96f2d77a7f6073b",
    ),
    (
        "en-US",
        "eng",
        "55c4aab802022b9f9849544b659d19ab6bb063b822dadd452d34336869327a89",
        "70420f5662fe17684ee0b13f913fd8c917a80504a281e8112e5cbfb3d5603a34",
    ),
];

fn key(text: &str) -> String {
    normalized(text)
        .chars()
        .filter(|c| c.is_alphabetic())
        .collect()
}

fn eligible(text: &str, lang: &str) -> bool {
    if !(12..=190).contains(&text.len())
        || !(4..=16).contains(&text.split_whitespace().count())
        || text
            .chars()
            .any(|c| !c.is_alphabetic() && !" .,?!؟،؛'’-‌".contains(c))
    {
        return false;
    }
    let normalized = normalized(text);
    let mut relevant = false;
    for word in normalized
        .split(|c: char| !c.is_alphabetic())
        .filter(|s| !s.is_empty())
    {
        let persian = word.chars().all(|c| matches!(c, '\u{0600}'..='\u{06ff}'));
        if (lang == "pes") != persian {
            return false;
        }
        // Conservative exclusion of the three MASSIVE development domains.
        if matches!(
            word,
            "weather"
                | "rain"
                | "snow"
                | "temperature"
                | "train"
                | "bus"
                | "taxi"
                | "flight"
                | "list"
                | "shopping"
                | "car"
                | "station"
                | "travel"
                | "traffic"
                | "airport"
                | "weer"
                | "regen"
                | "sneeuw"
                | "trein"
                | "auto"
                | "lijst"
                | "boodschappen"
                | "vliegtuig"
                | "verkeer"
                | "هوا"
                | "باران"
                | "برف"
                | "قطار"
                | "اتوبوس"
                | "تاکسی"
                | "فهرست"
                | "لیست"
                | "خرید"
                | "ماشین"
                | "پرواز"
                | "سفر"
        ) {
            return false;
        }
        relevant |= matches!(
            word,
            "music"
                | "song"
                | "call"
                | "phone"
                | "message"
                | "email"
                | "meeting"
                | "book"
                | "radio"
                | "dinner"
                | "breakfast"
                | "lunch"
                | "alarm"
                | "clock"
                | "movie"
                | "film"
                | "cook"
                | "light"
                | "coffee"
                | "tea"
                | "computer"
                | "muziek"
                | "lied"
                | "bellen"
                | "bel"
                | "telefoon"
                | "bericht"
                | "vergadering"
                | "boek"
                | "eten"
                | "ontbijt"
                | "wekker"
                | "klok"
                | "koken"
                | "licht"
                | "koffie"
                | "thee"
                | "موسیقی"
                | "آهنگ"
                | "تماس"
                | "زنگ"
                | "تلفن"
                | "پیام"
                | "ایمیل"
                | "جلسه"
                | "کتاب"
                | "رادیو"
                | "شام"
                | "صبحانه"
                | "ناهار"
                | "ساعت"
                | "فیلم"
                | "غذا"
                | "چراغ"
                | "قهوه"
                | "چای"
                | "کامپیوتر"
        );
    }
    relevant
}

fn pool(
    c: &Corpus,
    lang: &str,
    users: &str,
    sentences: &str,
) -> Result<Vec<Example>, &'static str> {
    let data = read_verified(
        &format!("Tatoeba/{lang}_user_languages.tsv"),
        1 << 20,
        users,
    )?;
    let owners: HashSet<_> = std::str::from_utf8(&data)
        .map_err(|_| "profiles")?
        .lines()
        .filter_map(|line| {
            let mut f = line.split('\t');
            if f.next()? == lang && f.next()? == "5" {
                f.next().filter(|id| !id.is_empty() && *id != "\\N")
            } else {
                None
            }
        })
        .collect();
    let mut seen: HashSet<_> = c.train.iter().chain(&c.dev).map(|r| key(&r.text)).collect();
    let data = read_verified(
        &format!("Tatoeba/{lang}_sentences_detailed.tsv"),
        210_000_000,
        sentences,
    )?;
    let mut choices = BTreeMap::new();
    for line in std::str::from_utf8(&data)
        .map_err(|_| "sentence encoding")?
        .lines()
    {
        let mut f = line.split('\t');
        let Some(id) = f.next().and_then(|v| v.parse::<u64>().ok()) else {
            continue;
        };
        if f.next() != Some(lang) {
            continue;
        }
        let (Some(text), Some(owner)) = (f.next(), f.next()) else {
            continue;
        };
        if !owners.contains(owner) || !eligible(text, lang) || !seen.insert(key(text)) {
            continue;
        }
        // A deterministic permutation avoids always taking the earliest authors.
        choices.insert(
            id.wrapping_mul(11400714819323198485),
            Example {
                text: text.to_owned(),
                id: format!("tatoeba-{lang}-{id}"),
                scenario: "supplement".into(),
                label: String::new(),
            },
        );
        if choices.len() > 1500 {
            choices.pop_last();
        }
    }
    Ok(choices.into_values().collect())
}

/// Append equal counts after the aligned MASSIVE split is frozen. Supplement
/// rows are independent sentences and must never be treated as parallel pairs.
pub fn enrich(all: &mut [Corpus]) -> Result<usize, &'static str> {
    if all.len() != 3 {
        return Err("language count");
    }
    let mut extra = Vec::new();
    for (c, (locale, lang, users, sentences)) in all.iter().zip(SOURCES) {
        if c.language != locale || c.train.iter().any(|r| r.id.starts_with("tatoeba-")) {
            return Err("unexpected corpus");
        }
        extra.push(pool(c, lang, users, sentences)?);
    }
    let count = extra.iter().map(Vec::len).min().ok_or("coverage")?;
    if count == 0 {
        return Err("no clean rows");
    }
    for (c, rows) in all.iter_mut().zip(extra) {
        c.train.extend(rows.into_iter().take(count));
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn restricts_topics_and_input() {
        assert!(eligible("لطفا چراغ را خاموش کن.", "pes"));
        assert!(eligible("Ik wil muziek horen.", "nld"));
        assert!(eligible("Please play some music.", "eng"));
        for text in [
            "Play music on the bus.",
            "My phone is 1234567.",
            "Please email me@example.com.",
            "Check the weather please.",
        ] {
            assert!(!eligible(text, "eng"));
        }
    }
}
