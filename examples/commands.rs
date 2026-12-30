//! Offline command evaluation. Never compile or execute a command.
#[path = "support/probes.rs"]
mod probes;
#[path = "../src/resources.rs"]
mod resources;
#[path = "support/selected.rs"]
mod selected;
mod support;
use probes::CASES;
use std::collections::{BTreeMap, BTreeSet};
use support::Run;
use yim::{
    corpus::{massive, Example},
    mlm::{Encoder, Sample, Shape},
    text::normalized,
    unigram::Unigram,
};
type Counts = BTreeMap<String, usize>;
fn words(s: &str) -> Vec<String> {
    normalized(s)
        .split(|c: char| !c.is_alphabetic() && c != '‌')
        .filter(|w| !w.is_empty())
        .map(String::from)
        .collect()
}
fn features(s: &str) -> Vec<String> {
    let mut ws = words(s);
    let pairs = ws.windows(2).map(|p| p.join(" ")).collect::<Vec<_>>();
    ws.extend(pairs);
    ws
}
fn denied(s: &str) -> bool {
    if normalized(s).contains("don't") {
        return true;
    }
    words(s).iter().any(|w| {
        matches!(
            w.as_str(),
            "نکن"
                | "نکنید"
                | "نذار"
                | "نشه"
                | "نمیخوام"
                | "نمی‌خوام"
                | "نگیر"
                | "نزن"
                | "نریز"
                | "niet"
                | "geen"
                | "nooit"
                | "not"
                | "never"
        )
    })
}
#[derive(serde::Serialize, serde::Deserialize, PartialEq)]
struct Model {
    labels: Vec<String>,
    weights: BTreeMap<String, Vec<f32>>,
    slots: BTreeMap<String, Counts>,
}
impl Model {
    fn scores(&self, x: &[String]) -> Vec<f32> {
        let mut scores = vec![0.; self.labels.len()];
        for w in x {
            if let Some(row) = self.weights.get(w) {
                for (s, v) in scores.iter_mut().zip(row) {
                    *s += v;
                }
            }
        }
        scores
    }
    fn predict(&self, s: &str) -> String {
        let scores = self.scores(&features(s));
        self.labels[(0..scores.len())
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap()]
        .clone()
    }
    fn slots(&self, s: &str) -> Vec<(String, String)> {
        let ws = words(s);
        let mut out = vec![];
        let mut i = 0;
        while i < ws.len() {
            let mut advance = 1;
            for n in (1..=5.min(ws.len() - i)).rev() {
                let key = ws[i..i + n].join(" ");
                if let Some(counts) = self.slots.get(&key) {
                    let (name, count) = counts.iter().max_by_key(|(_, n)| *n).unwrap();
                    if *count >= 2 {
                        out.push((name.clone(), key));
                        advance = n;
                        break;
                    }
                }
            }
            i += advance;
        }
        out
    }
}
fn fit(rows: &[Example], lang: usize) -> Run<Model> {
    let denied_rows: BTreeSet<_> = CASES.iter().map(|t| words(t.3[lang])).collect();
    let train: Vec<_> = rows
        .iter()
        .filter(|r| !denied_rows.contains(&words(&r.text)))
        .collect();
    let labels: Vec<_> = train
        .iter()
        .map(|r| r.label.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if labels.len() != 60 {
        return Err("intent coverage".into());
    }
    let mut model = Model {
        labels,
        weights: BTreeMap::new(),
        slots: BTreeMap::new(),
    };
    let ids: BTreeSet<_> = train.iter().map(|r| r.id.as_str()).collect();
    let (locale, sha) = [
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
    ][lang];
    let data =
        resources::read_verified(&format!("MASSIVE/1.1/data/{locale}.jsonl"), 16 << 20, sha)?;
    for line in std::str::from_utf8(&data)?.lines() {
        let r: serde_json::Value = serde_json::from_str(line)?;
        if r["partition"] != "train" || !ids.contains(r["id"].as_str().ok_or("id")?) {
            continue;
        }
        for fragment in r["annot_utt"]
            .as_str()
            .ok_or("annotation")?
            .split('[')
            .skip(1)
        {
            if let Some((tag, value)) = fragment
                .split_once(']')
                .and_then(|(s, _)| s.split_once(':'))
            {
                *model
                    .slots
                    .entry(words(value).join(" "))
                    .or_default()
                    .entry(tag.trim().to_owned())
                    .or_default() += 1;
            }
        }
    }
    let mut order: Vec<_> = train
        .iter()
        .map(|r| {
            (
                features(&r.text),
                model.labels.binary_search(&r.label).unwrap(),
            )
        })
        .collect();
    let mut seed = 42u64;
    for epoch in 0..5 {
        for i in (1..order.len()).rev() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            order.swap(i, (seed >> 32) as usize % (i + 1));
        }
        let mut loss = 0.;
        for (x, y) in &order {
            let mut s = model.scores(x);
            let peak = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            loss += peak - s[*y];
            for a in &mut s {
                *a = (*a - peak).exp();
            }
            let z = s.iter().sum::<f32>();
            loss += z.ln();
            for (i, p) in s.iter_mut().enumerate() {
                *p = (f32::from(i == *y) - *p / z) * 0.18 / (1. + epoch as f32 * 0.25);
            }
            for key in x {
                let w = model
                    .weights
                    .entry(key.clone())
                    .or_insert_with(|| vec![0.; s.len()]);
                for (a, b) in w.iter_mut().zip(&s) {
                    *a += b;
                }
            }
        }
        if !loss.is_finite() {
            return Err("nonfinite".into());
        }
        println!(
            "{locale} epoch={epoch} train={} loss={:.4}",
            train.len(),
            loss / order.len() as f32
        );
    }
    Ok(model)
}
fn probe(v: &Unigram, line: &str) -> Run<(String, Sample)> {
    let start = line.find('{').ok_or("probe")?;
    let end = line.find('}').ok_or("probe")? - 1;
    let s = line.replace(['{', '}'], "");
    let t = v.encode(&s)?;
    let positions = t
        .iter()
        .enumerate()
        .filter(|(_, p)| p.original.start < end && p.original.end > start)
        .map(|(i, _)| i)
        .collect();
    Ok((
        s,
        Sample {
            ids: t.iter().map(|p| p.id).collect(),
            positions,
        },
    ))
}
fn cloze(mut m: Encoder, v: &Unigram, name: &str) -> Run<()> {
    for lang in 0..3 {
        let mut hits = 0;
        for case in CASES {
            let (_, sample) = probe(v, case.3[lang])?;
            let s = m.batch(&[sample], false)?;
            hits += usize::from(s.predictions.iter().all(|p| p.1));
        }
        println!("cloze {name} step={} lang={lang} exact={hits}/10", m.step());
    }
    Ok(())
}
fn main() -> Run<()> {
    let (m, v) = selected::load()?;
    cloze(m, &v, "selected")?;
    for (name, run, step, sha) in [
        (
            "full",
            "99a6690a79a8054733f833b68ad5ca9c0a7fdca35633f9a720d5b0a72d9b40ae",
            2000,
            "ed6fd441736962d24bdd36fb8fdd9fb6ddad4c47a2c93e569bf3f6d9a4856c1e",
        ),
        (
            "expanded",
            "0f118ec77eb0df6dd97d443e7648e599b36de9c7d4a25e3559915af8dd70ace6",
            556,
            "049e1b6aab3ad8dd2e70f28a578a587ca2dffa1f4a634caefc78b0ec58bfa6f7",
        ),
        (
            "casual",
            "5a37b758cdcf065a66d9cc1ba790bd22e7e306da64d09b0d3fab7843e930151f",
            1056,
            "14103de2262fe99b129e9274420d99e31ff35aefaa71dac4901f9e09a8e83713",
        ),
    ] {
        let file = selected::reader(
            &format!("{name}-{}-{step:06}.ckpt", &run[..16]),
            700_000_000,
        )?;
        cloze(
            Encoder::resume(
                Shape::Section4,
                file,
                selected::digest(run)?,
                selected::digest(sha)?,
            )?,
            &v,
            name,
        )?;
    }
    for (lang, c) in massive()?.iter().enumerate() {
        let model = fit(&c.train, lang)?;
        let bytes = serde_json::to_vec(&model)?;
        let sha = <sha2::Sha256 as sha2::Digest>::digest(&bytes);
        let name = format!("intent-{}-{sha:x}.json", c.language);
        if !support::local_path(&name)?.try_exists()? {
            support::create_local(&name, &bytes)?;
        }
        use std::io::Read;
        let mut raw = vec![];
        selected::reader(&name, 100_000_000)?
            .take(100_000_001)
            .read_to_end(&mut raw)?;
        if raw != bytes || serde_json::from_slice::<Model>(&raw)? != model {
            return Err("command model readback".into());
        }
        let correct = c
            .dev
            .iter()
            .filter(|r| model.predict(&r.text) == r.label)
            .count();
        println!("{} dev={correct}/{}", c.language, c.dev.len());
        for (i, (intent, negative, detail, translations)) in CASES.iter().enumerate() {
            let (s, _) = probe(&v, translations[lang])?;
            let predicted = model.predict(&s);
            let slots = model.slots(&s);
            let hit = predicted == *intent;
            let neg = denied(&s) == *negative;
            let field = if detail[lang].is_empty() {
                "na"
            } else if slots.iter().any(|(_, v)| v == detail[lang]) {
                "yes"
            } else {
                "no"
            };
            println!(
                "{} {} {predicted} intent={hit} neg={neg} field={field}",
                c.language,
                i + 1
            );
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn negation_and_positive_controls() {
        for s in ["چراغ را خاموش نکن", "niet bellen", "do not send"] {
            assert!(denied(s));
        }
        for s in ["چراغ را خاموش کن", "bellen", "send"] {
            assert!(!denied(s));
        }
    }
}
