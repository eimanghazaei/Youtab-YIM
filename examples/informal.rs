//! Explicit informal-language continuation from the FP32 educational branch.
#[path = "support/conversation.rs"]
mod conversation;
#[path = "../src/resources.rs"]
mod resources;
mod support;
use conversation::Sets;
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;
use support::{local_path, Run};
use yim::{
    mlm::{Encoder, Sample, Shape},
    unigram::Unigram,
};

fn digest(s: &str) -> Run<[u8; 32]> {
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("digest".into());
    }
    let mut d = [0; 32];
    for (i, b) in d.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16)?;
    }
    Ok(d)
}

fn reader(name: &str, limit: u64) -> Run<BufReader<File>> {
    let path = local_path(name)?;
    let info = std::fs::symlink_metadata(&path)?;
    if info.is_symlink() || !info.is_file() || info.len() > limit {
        return Err("file type or size".into());
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if info.file_attributes() & 0x400 != 0 {
            return Err("link".into());
        }
    }
    Ok(BufReader::new(File::open(path)?))
}

fn main() -> Run<()> {
    let mut raw = vec![];
    reader("full-99a6690a79a80547.vocab.json", 4 << 20)?
        .take(4 << 20)
        .read_to_end(&mut raw)?;
    let v = Unigram::restore(
        &raw,
        digest("8dc07c77f535cc30d2712c8acb98912e67659ba42024762234c9ef605e1cc2ac")?,
    )?;
    let sets = conversation::prepare(&v)?;
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--prepare"] {
        return Ok(());
    }
    train(sets, &args, v.encode(" ")?[0].id)
}

const BASE: u32 = 556;
const PARENT: &str = "0f118ec77eb0df6dd97d443e7648e599b36de9c7d4a25e3559915af8dd70ace6";
const START: &str = "049e1b6aab3ad8dd2e70f28a578a587ca2dffa1f4a634caefc78b0ec58bfa6f7";
const BATCH: usize = 24;

fn identity(sets: &Sets) -> [u8; 32] {
    let mut h = Sha256::new();
    for file in [
        include_str!("informal.rs"),
        include_str!("support/conversation.rs"),
        include_str!("../src/mlm.rs"),
        include_str!("../src/mlm/block.rs"),
        include_str!("../src/mlm/snapshot.rs"),
        include_str!("../src/unigram.rs"),
        include_str!("../Cargo.lock"),
    ] {
        h.update(file.replace("\r\n", "\n").as_bytes());
        h.update([0]);
    }
    for data in std::iter::once(&sets.train).chain(&sets.dev) {
        h.update((data.len() as u64).to_le_bytes());
        for row in data {
            for sequence in [&row.ids, &row.positions] {
                h.update([sequence.len() as u8]);
                for &id in sequence {
                    h.update((id as u32).to_le_bytes());
                }
            }
        }
    }
    h.finalize().into()
}
fn hex(bytes: [u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn file_name(run: &str, step: u32) -> String {
    format!("casual-{}-{step:06}.ckpt", &run[..16])
}
fn snapshot(model: &Encoder, id: [u8; 32]) -> Run<()> {
    let name = file_name(&hex(id), model.step());
    let mut out = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(local_path(&name)?)?,
    );
    let hash = model.save(&mut out, id)?;
    out.flush()?;
    out.get_ref().sync_all()?;
    drop(out);
    let mut verify = Sha256::new();
    std::io::copy(&mut reader(&name, 700_000_000)?, &mut verify)?;
    if verify.finalize()[..] != hash {
        return Err("readback".into());
    }
    println!("saved={name} sha256={}", hex(hash));
    std::io::stdout().flush()?;
    Ok(())
}

// Report word-piece top-1 and whole-row correctness separately. No transcripts.
fn measure(
    model: &mut Encoder,
    sets: &[Vec<Sample>],
    rows: usize,
    ablate: Option<usize>,
) -> Run<()> {
    for (lang, set) in ["fa-IR", "nl-NL", "en-US"].iter().zip(sets) {
        let mut n = 0;
        let mut hits = 0;
        let mut exact = 0;
        let mut loss = 0.;
        let mut bins = [0f32; 10];
        let data = set.get(..rows).ok_or("holdout")?;
        for batch in data.chunks(BATCH) {
            let mut batch: Vec<_> = batch
                .iter()
                .map(|s| Sample {
                    ids: s.ids.clone(),
                    positions: s.positions.clone(),
                })
                .collect();
            if let Some(token) = ablate {
                for row in &mut batch {
                    for (i, id) in row.ids.iter_mut().enumerate() {
                        if !row.positions.contains(&i) {
                            *id = token;
                        }
                    }
                }
            }
            let s = model.batch(&batch, false)?;
            loss += s.loss * s.masked as f32;
            n += s.masked;
            let mut predictions = s.predictions.into_iter();
            for row in &batch {
                let mut ok = true;
                for _ in &row.positions {
                    let (p, hit) = predictions.next().ok_or("target count")?;
                    hits += usize::from(hit);
                    ok &= hit;
                    bins[((10. * p) as usize).min(9)] += p - f32::from(hit);
                }
                exact += usize::from(ok);
            }
        }
        println!(
            "{lang} step={} ablation={} loss={:.5} top1={hits}/{n} exact={exact}/{rows} ece={:.5}",
            model.step(),
            ablate.is_some(),
            loss / n as f32,
            bins.iter().map(|b| b.abs()).sum::<f32>() / n as f32
        );
        std::io::stdout().flush()?;
    }
    Ok(())
}

fn train(sets: Sets, args: &[String], space: usize) -> Run<()> {
    let id = identity(&sets);
    let run = hex(id);
    let end = BASE + sets.train.len().div_ceil(BATCH) as u32;
    let (step, path, expected, sha) = match args {
        [mode] if mode == "--train" => (
            BASE,
            "expanded-0f118ec77eb0df6d-000556.ckpt".to_owned(),
            digest(PARENT)?,
            digest(START)?,
        ),
        [mode, n, sha] if mode == "--verify" || mode == "--resume" => {
            let step = n.parse::<u32>()?;
            if step <= BASE || step > end {
                return Err("cursor bounds".into());
            }
            (step, file_name(&run, step), id, digest(sha)?)
        }
        _ => return Err("use --prepare, --train, --verify or --resume STEP SHA256".into()),
    };
    println!("run={run} step={step} end={end}");
    let mut model = Encoder::resume(Shape::Section4, reader(&path, 700_000_000)?, expected, sha)?;
    if model.step() != step {
        return Err("step".into());
    }
    if args[0] == "--verify" {
        return measure(&mut model, &sets.dev, 64, None);
    }
    if step == BASE {
        support::create_local(&format!("casual-{}.run", &run[..16]), run.as_bytes())?;
    }
    let timer = Instant::now();
    measure(&mut model, &sets.dev, 64, None)?;
    let mut targets = 0;
    let mut sum = 0.;
    let mut peak = 0f64;
    for batch in sets.train.chunks(BATCH).skip((step - BASE) as usize) {
        let stats = model.batch(batch, true)?;
        peak = peak.max(stats.gradient.ok_or("gradient")?);
        sum += stats.loss as f64 * stats.masked as f64;
        targets += stats.masked;
        let offset = model.step() - BASE;
        if offset == 1 || offset.is_multiple_of(10) || model.step() == end {
            println!("step={} per_language={} loss={:.5} mean={:.5} gradient_max={peak:.5} targets={targets} elapsed_s={:.1}",model.step(),(offset as usize*8).min(sets.train.len()/3),stats.loss,sum/targets as f64,timer.elapsed().as_secs_f32());
            std::io::stdout().flush()?;
        }
        if offset == 1 || offset.is_multiple_of(250) || model.step() == end {
            snapshot(&model, id)?;
            if offset > 1 && model.step() < end {
                measure(&mut model, &sets.dev, 64, None)?;
            }
        }
    }
    measure(&mut model, &sets.dev, 512, None)?;
    measure(&mut model, &sets.dev, 512, Some(space))
}
