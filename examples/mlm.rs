//! CPU pilot on parallel MASSIVE 1.1. No test partition, audio or network.
#[path = "support/full.rs"]
mod full;
mod support;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use support::{create_local, Run};
use yim::{
    corpus::{massive, Corpus, Example},
    mlm::{Encoder, Sample, Shape},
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

fn evaluate(
    model: &mut Encoder,
    sets: &[Vec<Sample>],
    all: &[Corpus],
    ablation: Option<usize>,
) -> Run<()> {
    let ablate = ablation.is_some();
    for (set, c) in sets.iter().zip(all) {
        let blank: Vec<_>;
        let data = if let Some(space) = ablation {
            blank = set
                .iter()
                .map(|s| Sample {
                    ids: s
                        .ids
                        .iter()
                        .enumerate()
                        .map(|(i, &id)| if s.positions.contains(&i) { id } else { space })
                        .collect(),
                    positions: s.positions.clone(),
                })
                .collect();
            &blank
        } else {
            set
        };
        let mut n = 0;
        let mut hits = 0;
        let mut bins = [0f32; 10];
        let mut loss = 0.;
        for batch in data.chunks(24) {
            let s = model.batch(batch, false)?;
            n += s.masked;
            for (prob, correct) in s.predictions {
                hits += usize::from(correct);
                bins[((prob * 10.) as usize).min(9)] += prob - f32::from(correct);
            }
            loss += s.loss * s.masked as f32;
        }
        println!(
            "{} step={} ablation={ablate} rows={} tokens={n} loss={:.5} acc={:.5} ece={:.5}",
            c.language,
            model.step(),
            set.len(),
            loss / n as f32,
            hits as f32 / n as f32,
            bins.iter().map(|b| b.abs()).sum::<f32>() / n as f32
        );
    }
    Ok(())
}

fn main() -> Run<()> {
    let mut all = massive()?;
    prepare(&mut all)?;
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|s| s == "--full") {
        return full::train(all, &args[1..]);
    }
    let vocab = Unigram::fit(
        all.iter()
            .flat_map(|c| c.train.iter().map(|r| r.text.as_str())),
        4096,
    )?;
    let bytes = serde_json::to_vec(&vocab)?;
    let vocab = Unigram::restore(&bytes, Sha256::digest(&bytes).into())?;
    let mut run = Sha256::new();
    run.update(b"massive-1.1-pilot-v1-seed42");
    run.update(&bytes);
    for c in &all {
        for r in c.train.iter().chain(&c.dev) {
            run.update(r.id.as_bytes());
            run.update([0]);
            run.update(r.text.as_bytes());
            run.update([0]);
        }
    }
    let identity: [u8; 32] = run.finalize().into();
    let hex = |val: [u8; 32]| val.iter().map(|b| format!("{b:02x}")).collect::<String>();
    println!(
        "run={} vocab={} train/source={} dev/source={}",
        hex(identity),
        vocab.size(),
        all[0].train.len(),
        all[0].dev.len()
    );
    let dev = samples(&all, &vocab, true, 9001)?;
    let (mut model, completed) = match args.as_slice() {
        [] => (Encoder::new(Shape::Pilot, 42), 0),
        [epoch, sha] if sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()) => {
            let epoch: u64 = epoch.parse()?;
            if !(1..=6).contains(&epoch) {
                return Err("epoch".into());
            }
            let mut digest = [0; 32];
            for (i, b) in digest.iter_mut().enumerate() {
                *b = u8::from_str_radix(&sha[i * 2..i * 2 + 2], 16)?;
            }
            let path = support::local_path(&format!("mlm-{}-e{epoch}.ckpt", &sha[..12]))?;
            let info = std::fs::symlink_metadata(&path)?;
            if !info.is_file() || info.is_symlink() || info.len() > 8 << 20 {
                return Err("snapshot path".into());
            }
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                if info.file_attributes() & 0x400 != 0 {
                    return Err("snapshot reparse point".into());
                }
            }
            let model =
                Encoder::resume(Shape::Pilot, std::fs::File::open(path)?, identity, digest)?;
            let rows: usize = samples(&all, &vocab, false, 43)?.iter().map(Vec::len).sum();
            if model.step() as u64 != epoch * rows.div_ceil(24) as u64 {
                return Err("epoch mismatch".into());
            }
            (model, epoch)
        }
        _ => return Err("expected epoch and trusted SHA-256".into()),
    };
    evaluate(&mut model, &dev, &all, None)?;
    for epoch in completed + 1..=6 {
        let mut train: Vec<_> = samples(&all, &vocab, false, 42 + epoch)?
            .into_iter()
            .flatten()
            .collect();
        let mut rng = 142 + epoch;
        for i in (1..train.len()).rev() {
            train.swap(i, next(&mut rng) % (i + 1));
        }
        let mut loss = 0.;
        let mut gradient = 0_f64;
        let mut masked = 0;
        for chunk in train.chunks(24) {
            let stats = model.batch(chunk, true)?;
            gradient = gradient.max(stats.gradient.ok_or("gradient")?);
            loss += stats.loss * stats.masked as f32;
            masked += stats.masked;
        }
        println!(
            "epoch={epoch} train={} masked={masked} loss={:.5} max_gradient={gradient:.6}",
            train.len(),
            loss / masked as f32
        );
        let mut checkpoint = Vec::new();
        let hash = model.save(&mut checkpoint, identity)?;
        model = Encoder::resume(Shape::Pilot, checkpoint.as_slice(), identity, hash)?;
        let key = format!("mlm-{}-e{epoch}", &hex(hash)[..12]);
        println!("checkpoint={key} sha256={}", hex(hash));
        create_local(&format!("{key}.ckpt"), &checkpoint)?;
        if epoch == 1 {
            create_local(&format!("{key}.vocab.json"), &bytes)?;
        }
        evaluate(&mut model, &dev, &all, None)?;
    }
    evaluate(&mut model, &dev, &all, Some(vocab.encode(" ")?[0].id))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(id: &str, text: &str, scenario: &str) -> Example {
        Example {
            id: id.into(),
            label: "task".into(),
            scenario: scenario.into(),
            text: text.into(),
        }
    }
    fn corpus(language: &'static str) -> Corpus {
        Corpus {
            language,
            train: vec![
                row("a", "go", "alarm"),
                row("b", "sun", "weather"),
                row("c", "stop", "alarm"),
            ],
            dev: vec![row("d", "rain", "weather"), row("e", "pause", "alarm")],
        }
    }
    #[test]
    fn excludes_whole_scenarios_and_parallel_duplicates() {
        let mut data = [corpus("fa"), corpus("nl"), corpus("en")];
        data[1].train[2].text = "GO".into();
        prepare(&mut data).unwrap();
        for c in &data {
            assert_eq!(c.train.len(), 1);
            assert_eq!(c.train[0].id, "a");
            assert_eq!(c.dev.len(), 1);
            assert_eq!(c.dev[0].id, "d");
        }
        data[1].dev[0].scenario = "alarm".into();
        assert!(prepare(&mut data).is_err());
    }
}
