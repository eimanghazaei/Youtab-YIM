//! Local evaluation only. Never return rows to a learner or print an utterance.
use super::{resources::read_verified, Run};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use yim::{contract::Language, text::normalized};

#[derive(Deserialize)]
struct Row {
    locale: String,
    partition: String,
    id: String,
    utt: String,
    annot_utt: String,
    intent: String,
    scenario: String,
}
pub struct Case {
    pub text: String,
    pub intent: String,
    pub fields: Vec<(String, String)>,
}
pub fn norm(s: &str) -> String {
    normalized(s)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}
fn key(s: &str) -> String {
    normalized(s)
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect()
}
fn annotation(r: &Row) -> Option<(Case, String)> {
    let mut plain = String::new();
    let mut template = String::new();
    let mut fields = Vec::new();
    let mut rest = r.annot_utt.as_str();
    while let Some((prefix, tail)) = rest.split_once('[') {
        let (label, after) = tail.split_once(']')?;
        let (tag, value) = label.split_once(':')?;
        let value = value.trim();
        let tag = tag.trim();
        if tag.is_empty() || value.is_empty() || value.contains('[') {
            return None;
        }
        fields.push((tag.to_string(), norm(value)));
        plain.push_str(prefix);
        plain.push_str(value);
        template.push_str(prefix);
        template.push_str(tag);
        rest = after;
    }
    plain.push_str(rest);
    template.push_str(rest);
    if norm(&plain) != norm(&r.utt) {
        return None;
    }
    fields.sort();
    Some((
        Case {
            text: r.utt.clone(),
            intent: r.intent.clone(),
            fields,
        },
        key(&template),
    ))
}
// Register is a proxy for sampling only. The model never sees the group.
fn register(s: &str, lang: Language) -> Option<usize> {
    let t = format!(
        " {} ",
        norm(s).replace(['.', ',', '?', '؟', '،', '!', '‌'], " ")
    );
    let (polite,casual)=match lang{
 Language::Fa=>("لطفا|لطفاً|کنید|بدهید|بگویید|نمایش|خواهم|آیا|است|شود|خواهد|برایم|می‌توانید|مایلم|نشان دهید","رو|یه|بهم|برام|بگو|میشه|شه|چیه|چنده|میخوام|می خوام|کجاست|بذار|بگیر|بده|بکن|کن|چطوره|تو|دارم"),
 Language::Nl=>("u|uw|kunt u|zou u|alstublieft|graag|wilt u|gelieve|geef mij|kan ik|ik wil graag","jij|je|mijn|even|nou|eens|me|alsjeblieft|hé|hoi|kun je|zeg|doe|wat is|kan je|wil je"),
 Language::En=>("please|could you|would you|may i|i would|i'd like|kindly|can you please|what is|i need to","hey|hi|what's|how's|i'm|i've|i'll|don't|let's|tell me|give me|show me|can you|wanna|gonna|play me|i want|where's|that's|ok|okay|yeah|get me"),
 };
    let has = |list: &str| list.split('|').any(|p| t.contains(&format!(" {p} ")));
    if has(polite) {
        Some(0)
    } else if has(casual) {
        Some(1)
    } else {
        None
    }
}

pub fn select(lang: Language) -> Run<Vec<Case>> {
    let (locale, hash) = match lang {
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
    let raw = read_verified(&format!("MASSIVE/1.1/data/{locale}.jsonl"), 16 << 20, hash)?;
    let mut seen = BTreeSet::new();
    let mut shapes = BTreeSet::new();
    let mut unique = BTreeSet::new();
    let mut pool = vec![];
    for line in raw.split(|b| *b == b'\n').filter(|l| !l.is_empty()) {
        let r: Row = serde_json::from_slice(line)?;
        if r.locale != locale || !unique.insert(r.id.clone()) {
            return Err("identity".into());
        }
        if r.partition != "test" {
            seen.insert(key(&r.utt));
            if let Some((_, shape)) = annotation(&r) {
                shapes.insert(shape);
            }
            continue;
        }
        if !(4..=30).contains(&r.utt.split_whitespace().count()) {
            continue;
        }
        if let (Some(group), Some((case, shape))) = (register(&r.utt, lang), annotation(&r)) {
            pool.push((
                Sha256::digest(format!("m05-v1-{}", r.id)),
                group,
                r.id,
                r.scenario,
                case,
                shape,
            ));
        }
    }
    pool.sort_by_key(|r| r.0);
    let mut groups: [Vec<Case>; 2] = [vec![], vec![]];
    let mut ids = Sha256::new();
    let mut scenarios = BTreeSet::new();
    for (_, group, id, scenario, case, shape) in pool {
        if groups[group].len() == 50 || shapes.contains(&shape) || seen.contains(&key(&case.text)) {
            continue;
        }
        seen.insert(key(&case.text));
        shapes.insert(shape);
        ids.update(format!("{group}:{id}\n"));
        scenarios.insert(scenario);
        groups[group].push(case);
    }
    println!(
        "{locale} groups={}/{} domains={} selection={:x}",
        groups[0].len(),
        groups[1].len(),
        scenarios.len(),
        ids.finalize()
    );
    if groups.iter().any(|g| g.len() != 50) {
        return Err("insufficient heldout".into());
    }
    Ok(groups.into_iter().flatten().collect())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_inconsistent_and_missing_fields_rejected() {
        let mut r = Row {
            locale: "en-US".into(),
            id: "1".into(),
            partition: "test".into(),
            scenario: "x".into(),
            intent: "dummy".into(),
            utt: "a b c".into(),
            annot_utt: "a [v : b] c".into(),
        };
        assert_eq!(annotation(&r).unwrap().0.fields[0].1, "b");
        for invalid in [
            "a [v : z] c",
            "a [v : b c",
            "a [v : [x : b]] c",
            "a [v : ] c",
        ] {
            r.annot_utt = invalid.into();
            assert!(annotation(&r).is_none());
        }
    }
}
