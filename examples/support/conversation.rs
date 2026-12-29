//! Collect natural informal sentences. Media, profiles and labels are never model inputs.
use super::{resources::read_verified, Run};
use std::collections::HashSet;
use yim::{corpus, mlm::Sample, supplement, text::normalized, unigram::Unigram};

fn alpha(s: &str) -> String {
    normalized(s)
        .chars()
        .filter(|c| c.is_alphabetic())
        .collect()
}

// The workbook shared string table is pinned. Accept only plain text runs,
// with no attributes other than xml:space and no markup or entities.
fn plain(item: &str) -> Option<&str> {
    let text = item
        .strip_prefix("<t>")
        .or_else(|| item.strip_prefix("<t xml:space=\"preserve\">"))?
        .split_once("</t></si>")?
        .0;
    (!text.contains(['<', '>', '&'])).then_some(text)
}

fn candidates(lang: usize, mut emit: impl FnMut(&str)) -> Run<()> {
    if lang == 0 {
        let raw = read_verified(
            "Informal/sharedStrings.xml",
            13_000_000,
            "58b9ce0229799804ed91fcdcc348250a6dacb917701ad07fd1e0c2cf531fa533",
        )?;
        for line in std::str::from_utf8(&raw)?
            .split("<si>")
            .skip(1)
            .filter_map(plain)
        {
            for s in line.split_inclusive(['.', '!', '؟', '؛']) {
                emit(s.trim());
            }
        }
        return Ok(());
    }
    let (code, users, rows) = match lang {
        1 => (
            "nld",
            "fac81cd0e1168a95e4d45636447121345ea7be971365264d8446b9c8fc26d4ba",
            "2d53d223c7b6cc4bf93a51064c9706cf43da2af4f0a663a6a96f2d77a7f6073b",
        ),
        2 => (
            "eng",
            "55c4aab802022b9f9849544b659d19ab6bb063b822dadd452d34336869327a89",
            "70420f5662fe17684ee0b13f913fd8c917a80504a281e8112e5cbfb3d5603a34",
        ),
        _ => return Err("language".into()),
    };
    let raw = read_verified(
        &format!("Tatoeba/{code}_user_languages.tsv"),
        1 << 20,
        users,
    )?;
    let native: HashSet<_> = std::str::from_utf8(&raw)?
        .lines()
        .filter_map(|line| {
            let mut fields = line.split('\t');
            if fields.next()? != code || fields.next()? != "5" {
                return None;
            }
            fields.next().filter(|s| !s.is_empty() && *s != "\\N")
        })
        .collect();
    let sentences = read_verified(
        &format!("Tatoeba/{code}_sentences_detailed.tsv"),
        210_000_000,
        rows,
    )?;
    for line in std::str::from_utf8(&sentences)?.lines() {
        let mut f = line.split('\t').skip(1);
        if let (Some(l), Some(text), Some(name)) = (f.next(), f.next(), f.next()) {
            if l == code && native.contains(name) {
                emit(text);
            }
        }
    }
    Ok(())
}

fn casual(lang: usize, w: &str) -> bool {
    match lang {
        0 => {
            matches!(
                w,
                "رو" | "یه"
                    | "واسه"
                    | "تو"
                    | "چرا"
                    | "چقدر"
                    | "یعنی"
                    | "اگه"
                    | "بهم"
                    | "برام"
                    | "همش"
                    | "اون"
                    | "اینو"
                    | "دیگه"
                    | "همون"
                    | "چجوری"
                    | "انقدر"
                    | "اینقدر"
                    | "اونقدر"
                    | "چیه"
                    | "کلا"
                    | "چطوری"
                    | "نیس"
                    | "اینا"
                    | "هستش"
                    | "بودش"
                    | "خوشم"
                    | "آخه"
                    | "مگه"
                    | "چی"
                    | "بشه"
                    | "نبودن"
                    | "اومد"
                    | "برسه"
                    | "بدین"
                    | "بدید"
                    | "بیاد"
                    | "خوبه"
                    | "میشه"
                    | "میکنم"
                    | "نمیکنم"
                    | "میخوام"
                    | "میخورد"
                    | "داره"
                    | "نداره"
                    | "هس"
                    | "دستتون"
                    | "مرسی"
                    | "ممنونم"
                    | "باشه"
                    | "بکنید"
                    | "باشین"
                    | "عالیه"
                    | "سرده"
                    | "نمیدونم"
                    | "بدن"
                    | "پولمو"
            ) || w.ends_with("تون")
                || w.ends_with("شون")
                || w.ends_with("مون")
        }
        1 => matches!(
            w,
            "je" | "jij"
                | "jou"
                | "jouw"
                | "jullie"
                | "hé"
                | "hoi"
                | "nou"
                | "lekker"
                | "toch"
                | "eens"
                | "even"
                | "hoor"
                | "oké"
                | "echt"
                | "zomaar"
                | "dankjewel"
                | "alsjeblieft"
                | "doei"
                | "goh"
                | "gewoon"
                | "niks"
                | "tuurlijk"
                | "joh"
                | "zeg"
                | "hè"
                | "prima"
                | "jawel"
                | "straks"
                | "graag"
                | "kom"
                | "leuk"
                | "sorry"
                | "bedankt"
                | "alweer"
                | "bel"
                | "zin"
                | "ga"
                | "gaaf"
                | "jaja"
                | "wou"
                | "mee"
                | "vind"
                | "eigenlijk"
                | "wel"
                | "wacht"
                | "nee"
        ),
        _ => matches!(
            w,
            "hey"
                | "hi"
                | "okay"
                | "yeah"
                | "nope"
                | "wow"
                | "buddy"
                | "guys"
                | "please"
                | "thanks"
                | "sure"
                | "cool"
                | "sorry"
                | "gonna"
                | "wanna"
                | "gotta"
                | "yep"
                | "really"
                | "alright"
                | "dude"
                | "guess"
        ),
    }
}

fn classify(line: &str, lang: usize) -> Option<bool> {
    if line.len() > 400 || !(4..=22).contains(&line.split_whitespace().count()) {
        return None;
    }
    let mut marked = false;
    let mut held = false;
    for word in line.split_whitespace() {
        if word.chars().count() > 30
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
            return None;
        }
        let key = alpha(word);
        if matches!(
            key.as_str(),
            "weather"
                | "train"
                | "taxi"
                | "bus"
                | "flight"
                | "list"
                | "shopping"
                | "trein"
                | "boodschappen"
                | "lijst"
                | "قطار"
                | "اتوبوس"
                | "هوا"
                | "خرید"
                | "فهرست"
                | "آدرس"
                | "شماره"
                | "خیابان"
                | "پلاک"
                | "تلفن"
                | "تماس"
                | "کد"
                | "email"
                | "address"
                | "adres"
                | "phone"
                | "telefoon"
        ) {
            return None;
        }
        marked |= casual(lang, &key);
        if lang == 2 {
            let token = word.to_lowercase().replace('’', "'");
            marked |= [
                "n't", "'re", "'ll", "'ve", "'m", "'d", "that's", "what's", "it's", "let's",
            ]
            .iter()
            .any(|s| token.trim_end_matches(['.', ',', '?', '!']).ends_with(s));
        }
        // Hold out drinks and pizza reviews, and family conversations in both Tatoeba languages.
        held |= matches!(
            key.as_str(),
            "پیتزا"
                | "پیتزاش"
                | "پیتزای"
                | "نوشابه"
                | "نوشیدنی"
                | "دوغ"
                | "mother"
                | "father"
                | "family"
                | "mom"
                | "mum"
                | "dad"
                | "brother"
                | "sister"
                | "parents"
                | "moeder"
                | "vader"
                | "familie"
                | "zus"
                | "broer"
                | "ouders"
                | "mama"
                | "papa"
        );
    }
    if lang == 1 {
        let lower = line.to_lowercase();
        marked |= [
            "kan ik ",
            "hoe kan ",
            "mag ik ",
            "wil ik ",
            "ik wil ",
            "ik heb ",
            "ik ben ",
            "zullen we ",
            "laten we ",
            "ik weet ",
            "ik kan ",
            "heb ik ",
        ]
        .iter()
        .any(|phrase| lower.starts_with(phrase));
    }
    marked.then_some(held)
}

fn next(seed: &mut u64) -> usize {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 32) as usize
}

pub struct Sets {
    pub train: Vec<Sample>,
    pub dev: Vec<Vec<Sample>>,
}

fn select(
    v: &Unigram,
    mut pool: Vec<String>,
    limit: usize,
    mut seed: u64,
) -> Run<Vec<(String, Sample)>> {
    for i in (1..pool.len()).rev() {
        pool.swap(i, next(&mut seed) % (i + 1));
    }
    // Prioritize vocabulary coverage, then randomize training order again.
    if limit > 512 {
        let mut known = HashSet::new();
        let mut common = vec![];
        let mut varied = vec![];
        for line in pool {
            let mut fresh = false;
            for word in line.split_whitespace().map(alpha) {
                fresh |= known.insert(word);
            }
            if fresh {
                varied.push(line);
            } else {
                common.push(line);
            }
        }
        varied.extend(common);
        pool = varied;
    }
    let mut output = vec![];
    for text in pool {
        let pieces = v.encode(&text)?;
        if pieces.len() > 64 {
            continue;
        }
        let mut positions = vec![];
        for (i, p) in pieces.iter().enumerate() {
            if text.as_bytes()[p.original.clone()]
                .iter()
                .any(|b| !b.is_ascii_whitespace() && !b.is_ascii_punctuation())
            {
                positions.push(i);
            }
        }
        if positions.is_empty() {
            continue;
        }
        for i in (1..positions.len()).rev() {
            positions.swap(i, next(&mut seed) % (i + 1));
        }
        positions.truncate(((positions.len() * 15 + 50) / 100).clamp(1, 8));
        positions.sort_unstable();
        output.push((
            text,
            Sample {
                ids: pieces.iter().map(|t| t.id).collect(),
                positions,
            },
        ));
        if output.len() == limit {
            break;
        }
    }
    for i in (1..output.len()).rev() {
        output.swap(i, next(&mut seed) % (i + 1));
    }
    Ok(output)
}

pub fn prepare(v: &Unigram) -> Run<Sets> {
    let mut all = corpus::massive()?;
    supplement::enrich(&mut all)?;
    let mut streams = vec![];
    let mut dev = vec![];
    for (lang, c) in all.into_iter().enumerate() {
        let mut seen: HashSet<_> = c
            .train
            .iter()
            .chain(&c.dev)
            .map(|row| alpha(&row.text))
            .collect();
        let mut train = vec![];
        let mut held = vec![];
        candidates(lang, |text| {
            if let Some(eval) = classify(text, lang) {
                if seen.insert(alpha(text)) {
                    if eval {
                        held.push(text.to_string());
                    } else {
                        train.push(text.to_string());
                    }
                }
            }
        })?;
        let train = select(v, train, 20_000, 411 + lang as u64)?;
        let held = select(v, held, 512, 1021 + lang as u64)?;
        println!(
            "{} available={} held={}",
            c.language,
            train.len(),
            held.len()
        );
        streams.push(train);
        dev.push(held.into_iter().map(|(_, row)| row).collect::<Vec<_>>());
    }
    let size = streams.iter().map(Vec::len).min().ok_or("coverage")?;
    for (lang, stream) in streams.iter_mut().enumerate() {
        stream.truncate(size);
        let mut words = 0;
        let mut types = HashSet::new();
        for (text, _) in stream.iter() {
            for key in text.split_whitespace().map(alpha).filter(|s| !s.is_empty()) {
                words += 1;
                types.insert(key);
            }
        }
        println!(
            "lang={lang} examples={size} words={words} types={}",
            types.len()
        );
        if size < 10_000 || types.len() < 10_000 || words < 10_000 || dev[lang].len() < 64 {
            return Err("insufficient coverage".into());
        }
    }
    let mut train = Vec::with_capacity(3 * size);
    for _ in 0..size {
        for stream in &mut streams {
            train.push(stream.pop().ok_or("empty")?.1);
        }
    }
    Ok(Sets { train, dev })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn excludes_private_and_separates_topics() {
        assert_eq!(classify("چرا غذا رو دیر آوردین؟", 0), Some(false));
        assert_eq!(classify("Waarom bel je je broer niet?", 1), Some(true));
        assert_eq!(classify("Hey, how's your sister?", 2), Some(true));
        assert_eq!(classify("Hey here's my address now.", 2), None);
        assert_eq!(classify("یه زنگ بزن به ۰۹۱۲۳۴", 0), None);
        assert_eq!(plain("<t>&amp;</t></si>"), None);
        assert_eq!(plain("<t>متن نظر</t></si>"), Some("متن نظر"));
    }
}
