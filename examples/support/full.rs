//! Section 4 FP32 training with a deterministic cursor and verified restart.
use super::*;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Write};
use std::time::Instant;

const BATCH: usize = 24;
const EPOCHS: u64 = 6;
const CONFIG: &[u8] = b"yim-full-v1-massive11-tatoeba20261226-seed42-b24-warm200-adam-0.00015";

fn hex(digest: [u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn name(run: &str, step: u32) -> String {
    format!("full-{}-{step:06}.ckpt", &run[..16])
}

fn artifact(key: &str, bytes: &[u8]) -> Run<()> {
    let path = support::local_path(key)?;
    if path.try_exists()? {
        let file = checked(key, bytes.len() as u64)?;
        let mut reader = BufReader::new(file);
        let mut hash = Sha256::new();
        std::io::copy(&mut reader, &mut hash)?;
        if hash.finalize() != Sha256::digest(bytes) {
            return Err("existing artifact mismatch".into());
        }
        return Ok(());
    }
    create_local(key, bytes)
}

fn checked(key: &str, limit: u64) -> Run<File> {
    let p = support::local_path(key)?;
    let info = std::fs::symlink_metadata(&p)?;
    if !info.is_file() || info.is_symlink() || info.len() > limit {
        return Err("invalid snapshot path".into());
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if info.file_attributes() & 0x400 != 0 {
            return Err("snapshot reparse point".into());
        }
    }
    Ok(File::open(p)?)
}

fn restore(args: &[String], identity: [u8; 32]) -> Run<Encoder> {
    match args {
        [] => {
            if support::local_path(&name(&hex(identity), 1))?.try_exists()? {
                return Err("existing run, supply trusted step and digest".into());
            }
            Ok(Encoder::new(Shape::Section4, 42))
        }
        [step, sha] if sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()) => {
            let step = step.parse::<u32>()?;
            let mut digest = [0; 32];
            for (i, b) in digest.iter_mut().enumerate() {
                *b = u8::from_str_radix(&sha[i * 2..i * 2 + 2], 16)?;
            }
            let f = checked(&name(&hex(identity), step), 700_000_000)?;
            let model = Encoder::resume(Shape::Section4, BufReader::new(f), identity, digest)?;
            if model.step() != step {
                return Err("restart step".into());
            }
            Ok(model)
        }
        _ => Err("expected --full [step sha256]".into()),
    }
}

fn save(model: &Encoder, id: [u8; 32]) -> Run<()> {
    let key = name(&hex(id), model.step());
    let path = support::local_path(&key)?;
    let file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let mut buffer = BufWriter::new(file);
    let digest = model.save(&mut buffer, id)?;
    buffer.flush()?;
    buffer.get_ref().sync_all()?;
    let mut hash = Sha256::new();
    std::io::copy(&mut BufReader::new(checked(&key, 700_000_000)?), &mut hash)?;
    if hash.finalize()[..] != digest {
        return Err("snapshot verification".into());
    }
    println!("saved={key} sha256={}", hex(digest));
    std::io::stdout().flush()?;
    Ok(())
}

pub(super) fn train(mut all: Vec<Corpus>, args: &[String]) -> Run<()> {
    let timer = Instant::now();
    let extra = yim::supplement::enrich(&mut all)?;
    let vocab = Unigram::fit(
        all.iter()
            .flat_map(|c| c.train.iter().map(|r| r.text.as_str())),
        32768,
    )?;
    let raw = serde_json::to_vec(&vocab)?;
    let digest = Sha256::digest(&raw).into();
    let vocab = Unigram::restore(&raw, digest)?;
    let mut hash = Sha256::new();
    hash.update(CONFIG);
    hash.update(digest);
    let mut code = Sha256::new();
    for file in [
        include_str!("full.rs"),
        include_str!("../mlm.rs"),
        include_str!("../../src/mlm.rs"),
        include_str!("../../src/mlm/block.rs"),
        include_str!("../../src/mlm/snapshot.rs"),
        include_str!("../../src/unigram.rs"),
        include_str!("../../src/corpus.rs"),
        include_str!("../../src/supplement.rs"),
        include_str!("../../src/text.rs"),
        include_str!("../../Cargo.lock"),
    ] {
        code.update(file.replace("\r\n", "\n").as_bytes());
    }
    let code: [u8; 32] = code.finalize().into();
    hash.update(code);
    let mut manifest = String::new();
    for c in &all {
        for (split, rows) in [("train", &c.train), ("dev", &c.dev)] {
            for row in rows {
                let line = format!("{}\t{split}\t{}\n", c.language, row.id);
                hash.update(&line);
                hash.update(row.text.as_bytes());
                hash.update([0]);
                manifest.push_str(&line);
            }
        }
    }
    let id: [u8; 32] = hash.finalize().into();
    let run = hex(id);
    println!(
        "run={run} code={} vocab={} sha256={} train={} extra={} per_language",
        hex(code),
        vocab.size(),
        hex(digest),
        all[0].train.len(),
        extra
    );
    if vocab.size() != 32768 {
        return Err("incomplete vocabulary".into());
    }
    artifact(&format!("full-{}.vocab.json", &run[..16]), &raw)?;
    artifact(&format!("full-{}.ids.tsv", &run[..16]), manifest.as_bytes())?;
    let dev = samples(&all, &vocab, true, 9001)?;
    let mut quick = samples(&all, &vocab, true, 9001)?;
    for c in &mut quick {
        c.truncate(24);
    }
    let mut model = restore(args, id)?;
    let mut cursor = 0;
    evaluate(&mut model, &quick, &all, None)?;
    for epoch in 1..=EPOCHS {
        let sets = samples(&all, &vocab, false, 42 + epoch)?;
        let size = sets[0].len();
        let mut streams = Vec::new();
        for (i, mut set) in sets.into_iter().enumerate() {
            let mut rng = 142 + epoch + 100 * i as u64;
            for j in (1..set.len()).rev() {
                set.swap(j, next(&mut rng) % (j + 1));
            }
            streams.push(set.into_iter());
        }
        let mut rows = Vec::with_capacity(size * 3);
        for _ in 0..size {
            for stream in &mut streams {
                rows.push(stream.next().ok_or("balance")?);
            }
        }
        let end = cursor + rows.len().div_ceil(BATCH) as u32;
        println!("epoch={epoch} train_per_language={size} end_step={end}");
        if end <= model.step() {
            cursor = end;
            continue;
        }
        let mut targets = 0;
        let mut loss = 0_f64;
        let mut peak = 0_f64;
        for batch in rows.chunks(BATCH) {
            cursor += 1;
            if cursor <= model.step() {
                continue;
            }
            let stats = model.batch(batch, true)?;
            targets += stats.masked;
            loss += f64::from(stats.loss) * stats.masked as f64;
            peak = peak.max(stats.gradient.ok_or("missing gradient")?);
            if cursor <= 3 || cursor.is_multiple_of(10) || cursor == end {
                println!("step={cursor} loss={:.6} mean={:.6} max_grad={peak:.5} masks={targets} elapsed_s={:.1}",stats.loss,loss/targets as f64,timer.elapsed().as_secs_f32());
                std::io::stdout().flush()?;
            }
            if matches!(cursor, 1 | 32) || cursor.is_multiple_of(500) || cursor == end {
                save(&model, id)?;
            }
            if cursor == 32 || cursor.is_multiple_of(250) {
                evaluate(&mut model, &quick, &all, None)?;
            }
        }
        evaluate(&mut model, &dev, &all, None)?;
    }
    if cursor != model.step() {
        return Err("unexpected final cursor".into());
    }
    evaluate(&mut model, &dev, &all, Some(vocab.encode(" ")?[0].id))
}
