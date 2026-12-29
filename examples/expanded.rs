//! Separate, explicitly opted-in FP32 continuation on educational sentences.
#[path = "support/education.rs"]
mod education;
#[path = "../src/resources.rs"]
mod resources;
mod support;
use education::Data;
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;
use support::{local_path, Run};
use yim::{
    mlm::{Encoder, Sample, Shape},
    unigram::Unigram,
};

const PARENT: &str = "99a6690a79a8054733f833b68ad5ca9c0a7fdca35633f9a720d5b0a72d9b40ae";
const STEP500: &str = "7d4587dfddcbb360c93582189106e015c830e3c8a220d389297a57b5b944b50c";
const VOCAB: &str = "8dc07c77f535cc30d2712c8acb98912e67659ba42024762234c9ef605e1cc2ac";
const BATCH: usize = 24;

fn digest(hex: &str) -> Run<[u8; 32]> {
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid digest".into());
    }
    let mut bytes = [0; 32];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)?;
    }
    Ok(bytes)
}
fn input(key: &str, limit: u64) -> Run<BufReader<File>> {
    let path = local_path(key)?;
    let meta = std::fs::symlink_metadata(&path)?;
    if meta.is_symlink() || !meta.is_file() || meta.len() > limit {
        return Err("invalid file".into());
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return Err("reparse point".into());
        }
    }
    Ok(BufReader::new(File::open(path)?))
}
fn hex(d: [u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn identity(data: &Data) -> [u8; 32] {
    let mut h = Sha256::new();
    for source in [
        include_str!("expanded.rs"),
        include_str!("support/education.rs"),
        include_str!("../src/mlm.rs"),
        include_str!("../src/mlm/block.rs"),
        include_str!("../src/mlm/snapshot.rs"),
        include_str!("../src/unigram.rs"),
        include_str!("../Cargo.lock"),
    ] {
        h.update(source.replace("\r\n", "\n").as_bytes());
        h.update([0]);
    }
    for set in std::iter::once(&data.train).chain(&data.dev) {
        h.update((set.len() as u64).to_le_bytes());
        for row in set {
            for ids in [&row.ids, &row.positions] {
                h.update((ids.len() as u64).to_le_bytes());
                for &id in ids {
                    h.update((id as u64).to_le_bytes());
                }
            }
        }
    }
    h.finalize().into()
}
fn name(run: &str, step: u32) -> String {
    format!("expanded-{}-{step:06}.ckpt", &run[..16])
}
fn save(model: &Encoder, id: [u8; 32]) -> Run<()> {
    let key = name(&hex(id), model.step());
    let mut writer = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(local_path(&key)?)?,
    );
    let hash = model.save(&mut writer, id)?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    drop(writer);
    let mut check = Sha256::new();
    std::io::copy(&mut input(&key, 700_000_000)?, &mut check)?;
    if check.finalize()[..] != hash {
        return Err("readback".into());
    }
    println!("saved={key} sha256={}", hex(hash));
    std::io::stdout().flush()?;
    Ok(())
}
fn eval(m: &mut Encoder, sets: &[Vec<Sample>], all: bool) -> Run<()> {
    for (locale, set) in ["fa-IR", "nl-NL", "en-US"].iter().zip(sets) {
        let mut n = 0;
        let mut hits = 0;
        let mut loss = 0.;
        let mut bins = [0f32; 10];
        let rows = if all { set.len() } else { 64 };
        for batch in set[..rows].chunks(BATCH) {
            let s = m.batch(batch, false)?;
            loss += s.loss * s.masked as f32;
            n += s.masked;
            for (p, hit) in s.predictions {
                hits += usize::from(hit);
                bins[((p * 10.) as usize).min(9)] += p - f32::from(hit);
            }
        }
        println!(
            "{locale} step={} rows={rows} targets={n} loss={:.5} top1={hits}/{n} ece={:.5}",
            m.step(),
            loss / n as f32,
            bins.iter().map(|x| x.abs()).sum::<f32>() / n as f32
        );
    }
    Ok(())
}

fn main() -> Run<()> {
    let now = Instant::now();
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut raw = vec![];
    input("full-99a6690a79a80547.vocab.json", 4 << 20)?
        .take(4 << 20)
        .read_to_end(&mut raw)?;
    let v = Unigram::restore(&raw, digest(VOCAB)?)?;
    let data = education::prepare(&v)?;
    let id = identity(&data);
    let run = hex(id);
    let total = data.train.len().div_ceil(BATCH) as u32;
    println!(
        "run={run} per_language={} local_fa={} steps={total}",
        data.train.len() / 3,
        data.private_rows
    );
    let (path, expected, checksum, step) = match args.as_slice() {
        [mode] if mode == "--prepare" => return Ok(()),
        [mode] if mode == "--train" => (
            "full-99a6690a79a80547-000500.ckpt".to_owned(),
            digest(PARENT)?,
            digest(STEP500)?,
            500,
        ),
        [mode, s, hash] if mode == "--resume" || mode == "--verify" => {
            let step = s.parse::<u32>()?;
            if step <= 500 || step > 500 + total {
                return Err("cursor bounds".into());
            }
            (name(&run, step), id, digest(hash)?, step)
        }
        _ => return Err("use --prepare, --train, --verify or --resume STEP SHA256".into()),
    };
    let mut m = Encoder::resume(
        Shape::Section4,
        input(&path, 700_000_000)?,
        expected,
        checksum,
    )?;
    if m.step() != step {
        return Err("cursor".into());
    }
    if args[0] == "--verify" {
        return eval(&mut m, &data.dev, false);
    }
    if step == 500 {
        support::create_local(&format!("expanded-{}.run", &run[..16]), run.as_bytes())?;
    }
    eval(&mut m, &data.dev, false)?;
    let mut sum = 0.;
    let mut n = 0;
    let mut max_grad = 0f64;
    for batch in data.train.chunks(BATCH).skip((step - 500) as usize) {
        let s = m.batch(batch, true)?;
        sum += s.loss as f64 * s.masked as f64;
        n += s.masked;
        max_grad = max_grad.max(s.gradient.ok_or("no gradients")?);
        let offset = m.step() - 500;
        if offset == 1 || offset.is_multiple_of(10) || offset == total {
            println!("step={} per_language={} mean_loss={:.5} grad_max={max_grad:.5} masked={n} elapsed_s={:.1}",m.step(),(offset as usize*8).min(data.train.len()/3),sum/n as f64,now.elapsed().as_secs_f32());
            std::io::stdout().flush()?;
        }
        if offset == 1
            || offset as usize == data.private_rows.div_ceil(8)
            || offset.is_multiple_of(500)
            || offset == total
        {
            save(&m, id)?;
        }
        if offset.is_multiple_of(250) && offset != total {
            eval(&mut m, &data.dev, false)?;
        }
    }
    eval(&mut m, &data.dev, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bind_masks_and_order() {
        let mut d = Data {
            train: vec![Sample {
                ids: vec![10, 11],
                positions: vec![0],
            }],
            dev: vec![],
            private_rows: 0,
        };
        let first = identity(&d);
        d.train[0].positions[0] = 1;
        assert_ne!(first, identity(&d));
        assert!(digest(&"x".repeat(64)).is_err());
        assert!(digest(STEP500).is_ok());
    }
}
