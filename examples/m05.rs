//! Fixed evaluation. Does not fit parameters or emit examples or labels.
#[path = "support/heldout.rs"]
mod heldout;
#[path = "support/probes.rs"]
mod probes;
#[path = "../src/resources.rs"]
mod resources;
use heldout::{norm, Case};
use std::{collections::BTreeMap, time::Instant};
use yim::{
    contract::Language,
    understanding::{understand, Analyzer, Frame, Mode, Reference},
};
type Run<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Default)]
struct Score {
    count: usize,
    issued: usize,
    correct: usize,
    exact: usize,
    top5: usize,
    labels: BTreeMap<String, [usize; 3]>,
    fields: [usize; 3],
    bins: [f64; 10],
    micros: Vec<u128>,
}
fn f1([tp, expected, predicted]: [usize; 3]) -> f64 {
    (2 * tp) as f64 / (expected + predicted).max(1) as f64
}
impl Score {
    fn add(&mut self, c: &Case, frames: &[Frame], time: u128) {
        self.count += 1;
        self.micros.push(time);
        self.labels.entry(c.intent.clone()).or_default()[1] += 1;
        self.fields[1] += c.fields.len();
        let mut predicted: Vec<_> = frames
            .iter()
            .flat_map(|f| &f.details)
            .map(|d| (d.kind.clone(), norm(&d.raw)))
            .collect();
        predicted.sort();
        self.fields[2] += predicted.len();
        let exact = predicted == c.fields;
        for pair in &c.fields {
            if let Some(i) = predicted.iter().position(|v| v == pair) {
                predicted.swap_remove(i);
                self.fields[0] += 1;
            }
        }
        if let [f] = frames {
            self.top5 += usize::from(f.ranking.iter().any(|h| h.intent == c.intent));
            if let Some(label) = f.intent() {
                self.issued += 1;
                let valid = label == c.intent;
                self.correct += usize::from(valid);
                self.exact += usize::from(exact && valid);
                let entry = self.labels.entry(label.to_string()).or_default();
                entry[2] += 1;
                entry[0] += usize::from(valid);
                let p = f.ranking[0].confidence as f64;
                self.bins[((10. * p) as usize).min(9)] += p - f64::from(valid);
            }
        }
    }
    fn report(&mut self, name: &str) {
        self.micros.sort_unstable();
        let n = self.count as f64;
        let macro_f1 =
            self.labels.values().map(|row| f1(*row)).sum::<f64>() / self.labels.len() as f64;
        let ece = self.bins.iter().map(|p| p.abs()).sum::<f64>() / self.issued.max(1) as f64;
        println!("{name} n={} intent={} macroF1={:.2} slots={:.2} counts={:?} exact={} R5={} coverage={} abstain={} p95_us={} ECE={:.2}",
 self.count,self.correct,100.*macro_f1,100.*f1(self.fields),self.fields,self.exact,self.top5,self.issued,self.count-self.issued,self.micros[(n*0.95).ceil()as usize-1],100.*ece);
    }
}

fn probes(model: &Analyzer, lang: usize, context: bool) -> Run<()> {
    let mut hits = 0;
    let mut details = 0;
    let mut neg_errors = 0;
    let mut joint = 0;
    for (intent, negative, values, lines) in probes::CASES {
        let s = lines[lang].replace(['{', '}'], "");
        let f = model.parse(&s, context)?;
        let correct = f.len() == 1 && f[0].intent() == Some(intent);
        let neg = f.len() == 1 && f[0].prohibitions.is_empty() != negative;
        let found = f
            .iter()
            .flat_map(|r| &r.details)
            .any(|d| norm(&d.raw) == values[lang]);
        hits += usize::from(correct);
        details += usize::from(found);
        neg_errors += usize::from(!neg);
        joint += usize::from(correct && neg && (values[lang].is_empty() || found));
    }
    println!("dev10 context={context} intent={hits} selected_fields={details}/6 neg_errors={neg_errors} joint={joint}");
    Ok(())
}
fn compare(lang: Language, rows: &[Case], groups: bool) -> Run<()> {
    let baseline = Analyzer::open(lang)?;
    let reference = Reference::open(lang)?;
    println!("{lang:?} fresh={groups}");
    for name in ["frozen", "fields_only", "roles", "reference"] {
        let mut score = Score::default();
        let mut sub = [Score::default(), Score::default()];
        for (i, row) in rows.iter().enumerate() {
            let start = Instant::now();
            let f = match name {
                "frozen" => baseline.parse(&row.text, false)?,
                "fields_only" => reference.fields_only(&row.text)?,
                _ => reference.parse(&row.text, name == "reference")?,
            };
            let us = start.elapsed().as_micros();
            score.add(row, &f, us);
            if groups {
                sub[usize::from(i >= 35)].add(row, &f, us);
            }
        }
        score.report(name);
        if groups {
            for (g, s) in sub.iter_mut().enumerate() {
                s.report(&format!("{name}-{g}"));
            }
        }
    }
    Ok(())
}

fn main() -> Run<()> {
    let mode = std::env::args().nth(1);
    if mode.as_deref() == Some("--fresh") {
        for (lang, rows) in heldout::fresh()? {
            compare(lang, &rows, true)?;
        }
        return Ok(());
    }
    if mode.as_deref() == Some("--reference-dev") {
        for (lang, corpus) in [Language::Fa, Language::Nl, Language::En]
            .into_iter()
            .zip(yim::corpus::massive()?)
        {
            compare(lang, &heldout::development(lang, &corpus)?, false)?;
        }
        return Ok(());
    }
    if !matches!(mode.as_deref(), None | Some("--development" | "--audit")) {
        return Err("unexpected option".into());
    }
    let dry = mode.as_deref() == Some("--audit");
    for (index, lang) in [Language::Fa, Language::Nl, Language::En]
        .into_iter()
        .enumerate()
    {
        if mode.as_deref() == Some("--development") {
            let model = Analyzer::open(lang)?;
            probes(&model, index, false)?;
            probes(&model, index, true)?;
            continue;
        }
        let rows = heldout::select(lang)?;
        if dry {
            continue;
        }
        let model = Analyzer::open(lang)?;
        for (name, mode) in [
            ("cue", Some(Mode::Lexical)),
            ("context", Some(Mode::Context)),
            ("no_slots", Some(Mode::NoDetails)),
            ("frozen", None),
            ("no_context_slots", None),
            ("hybrid", None),
        ] {
            let mut total = Score::default();
            for (group, subset) in rows.chunks(50).enumerate() {
                let mut split = Score::default();
                for row in subset {
                    let start = Instant::now();
                    let frames = match mode {
                        Some(m) => understand(&row.text, lang, m)?,
                        None if name == "no_context_slots" => {
                            model.without_contextual_slots(&row.text)?
                        }
                        None => model.parse(&row.text, name == "hybrid")?,
                    };
                    let duration = start.elapsed().as_micros();
                    total.add(row, &frames, duration);
                    split.add(row, &frames, duration);
                }
                if name == "hybrid" || name == "context" {
                    split.report(&format!("{name}-{group}"));
                }
            }
            total.report(name);
        }
    }
    Ok(())
}
