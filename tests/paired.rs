//! M06 local paired retrieval baseline. No training, transcripts or audio in logs.
#[path = "../src/acoustic/validation/fleurs.rs"]
mod fleurs;
#[path = "../src/resources.rs"]
mod resources;
#[path = "../examples/support/selected.rs"]
mod selected;
#[path = "../examples/support/mod.rs"]
#[allow(dead_code)] // Only the read path is required by selected.
mod support;
use fleurs::{distance, pcm, words, RECORDS};
use resources::read_verified;
use std::time::Instant;
use support::Run;
use yim::{
    acoustic::{decode, encode, Context, Language},
    audio::Frontend,
    checkpoint,
    mlm::Encoder,
    retrieval::Embedding,
    text::normalized,
    unigram::Unigram,
};

fn pool(rows: impl Iterator<Item = [f32; 512]>) -> Run<Embedding> {
    let mut sum = [0f32; 512];
    let mut n = 0;
    for row in rows {
        n += 1;
        if n > 2048 {
            return Err("state limit".into());
        }
        for (total, x) in sum.iter_mut().zip(row) {
            *total += x;
        }
    }
    if n == 0 {
        return Err("empty state sequence".into());
    }
    Ok(Embedding::new(&sum.map(|x| x / n as f32))?)
}

fn text(model: &Encoder, vocab: &Unigram, value: &str) -> Run<Embedding> {
    let ids: Vec<_> = vocab.encode(value)?.into_iter().map(|t| t.id).collect();
    let states = model.encode(&ids)?;
    if states.ncols() != 512 {
        return Err("text shape".into());
    }
    pool(states.outer_iter().map(|r| std::array::from_fn(|i| r[i])))
}

// Count ties against the query. A collapsed embedding cannot get credit by row order.
fn rank(query: &Embedding, expected: usize, refs: &[Embedding]) -> Run<usize> {
    let score = query.cosine(refs.get(expected).ok_or("missing pair")?);
    Ok(refs.iter().filter(|v| query.cosine(v) >= score).count())
}

#[test]
fn paired_bounds_ties_and_identity() -> Run<()> {
    assert!(pool(std::iter::empty()).is_err());
    assert!(pool([[f32::NAN; 512]].into_iter()).is_err());
    assert!(pool([[f32::INFINITY; 512]].into_iter()).is_err());
    assert!(pool([[1.; 512], [-1.; 512]].into_iter()).is_err());
    assert!(pool(std::iter::repeat_n([1.; 512], 2049)).is_err());
    let a = Embedding::new(&[1.; 512])?;
    let b = Embedding::new(&[-1.; 512])?;
    let refs = [a.clone(), b.clone(), b.clone()];
    assert_eq!(rank(&a, 0, &refs)?, 1);
    assert_eq!(rank(&b, 1, &refs)?, 2);
    assert_eq!(rank(&a, 1, &refs)?, 3);
    assert!(rank(&a, 3, &refs).is_err());
    assert!(a.fuse(&b).is_err());
    assert!(checkpoint::load("nl").is_err());
    Ok(())
}

#[test]
#[ignore = "local M06 paired FLEURS dev, original en-fa and selected text weights"]
fn paired_fleurs() -> Run<()> {
    let (model, vocab) = selected::load()?;
    let master = checkpoint::load("en-fa")?;
    for (index, (locale, lang, hash)) in [
        (
            "fa_ir",
            Language::Persian,
            "cac693cd94e40fa00dcffff99a684920d1ff15589f091f977f17a2b702938b12",
        ),
        (
            "en_us",
            Language::English,
            "9d57ee7e91e9d4c92edb39f6bbea668ef8dc2a3ff96eb510d5580b2ad05d17ec",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let dir = format!("evaluation/FLEURS/{locale}");
        let bytes = read_verified(&format!("{dir}/dev.tsv"), 400000, hash)?;
        let labels = std::str::from_utf8(&bytes)?;
        let mut refs = vec![];
        let mut queries = vec![];
        let mut elapsed = vec![];
        let (mut errors, mut total) = (0, 0);
        for row in RECORDS.lines().skip(index * 12).take(12) {
            let (file, digest) = row.split_once(' ').ok_or("manifest")?;
            let samples = pcm(&read_verified(&format!("{dir}/{file}"), 2_000_000, digest)?)?;
            let name = file.strip_prefix("dev/").ok_or("split")?;
            let mut matching = labels
                .lines()
                .filter(|s| s.split('\t').nth(1) == Some(name));
            let reference = matching
                .next()
                .and_then(|s| s.split('\t').nth(3))
                .ok_or("missing label")?;
            if matching.next().is_some() || words(reference).is_empty() {
                return Err("invalid reference".into());
            }
            refs.push(text(&model, &vocab, reference)?);
            let start = Instant::now();
            let mut front = Frontend::default();
            let mut frames = front.push(16000, &samples)?;
            frames.extend(front.finish()?);
            let states = encode(&master, &frames, lang, Context::File)?;
            let direct = pool(states.iter().copied())?;
            let asr = decode(&master, &states, lang)?;
            let transcribed = text(&model, &vocab, &asr.text)?;
            let fused = direct.fuse(&transcribed)?;
            elapsed.push(start.elapsed().as_millis());
            queries.push([transcribed, direct, fused]);
            let gold = words(reference);
            errors += distance(&gold, &words(&asr.text));
            total += gold.len();
        }
        assert_eq!(queries.len(), 12);
        elapsed.sort_unstable();
        println!(
            "{locale} WER={errors}/{total} paired_p95_ms={}",
            elapsed[11]
        );
        for (branch, name) in ["transcript", "direct", "fused"].into_iter().enumerate() {
            let mut hit = [0; 2];
            for (i, q) in queries.iter().enumerate() {
                let r = rank(&q[branch], i, &refs)?;
                hit[0] += usize::from(r == 1);
                hit[1] += usize::from(r <= 5);
            }
            println!("{locale} {name} top1={}/12 recall5={}/12", hit[0], hit[1]);
        }
    }
    Ok(())
}
