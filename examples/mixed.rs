//! Mixed replay with a read-only encoder. No candidate can promote itself.
#[path = "support/conversation.rs"]
mod conversation;
#[path = "support/mix.rs"]
mod mix;
#[path = "../src/resources.rs"]
mod resources;
#[path = "support/selected.rs"]
mod selected;
mod support;
use selected::{reader, BASE, START};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::time::Instant;
use support::{create_local, Run};
use yim::mlm::{Adjustment, Encoder, Sample};

#[derive(serde::Serialize, serde::Deserialize)]
struct Candidate {
    run: String,
    step: usize,
    heads: [Adjustment; 3],
}
fn identity() -> String {
    let mut h = Sha256::new();
    for s in [
        include_str!("mixed.rs"),
        include_str!("support/mix.rs"),
        include_str!("support/selected.rs"),
        include_str!("support/conversation.rs"),
        include_str!("../src/mlm/frozen.rs"),
        include_str!("../src/mlm.rs"),
        include_str!("../src/mlm/block.rs"),
        include_str!("../src/unigram.rs"),
        include_str!("../src/supplement.rs"),
        include_str!("../src/corpus.rs"),
        include_str!("../Cargo.lock"),
    ] {
        h.update(s.replace("\r\n", "\n").as_bytes());
        h.update([0]);
    }
    format!("{:x}", h.finalize())
}
fn snapshot(c: &Candidate) -> Run<()> {
    let raw = serde_json::to_vec(c)?;
    let hash = format!("{:x}", Sha256::digest(&raw));
    let key = format!("mixed-{}-{:06}.json", &c.run[..16], c.step);
    create_local(&key, &raw)?;
    let mut check = vec![];
    reader(&key, 100000)?.take(100001).read_to_end(&mut check)?;
    if raw != check {
        return Err("readback".into());
    }
    println!("saved={key} sha256={hash}");
    Ok(())
}
fn restore(step: usize, hash: &str, run: &str) -> Run<Candidate> {
    if step > mix::STEPS {
        return Err("step".into());
    }
    let mut bytes = vec![];
    reader(&format!("mixed-{}-{step:06}.json", &run[..16]), 100000)?
        .take(100001)
        .read_to_end(&mut bytes)?;
    if format!("{:x}", Sha256::digest(&bytes)) != hash {
        return Err("digest".into());
    }
    let c: Candidate = serde_json::from_slice(&bytes)?;
    if c.run != run || c.step != step {
        return Err("identity".into());
    }
    Ok(c)
}
fn measure(m: &Encoder, a: &mut Adjustment, set: &[Sample]) -> Run<(usize, f32, f32)> {
    let mut hits = 0;
    let mut n = 0;
    let mut loss = 0.;
    let mut bins = [0f32; 10];
    for b in set.chunks(24) {
        let s = a.step(m, b, 0.)?;
        n += s.count;
        hits += s.hits;
        loss += s.loss * s.count as f32;
        for (v, w) in bins.iter_mut().zip(s.calibration) {
            *v += w;
        }
    }
    if n == 0 {
        return Err("empty evaluation".into());
    }
    Ok((
        hits,
        loss / n as f32,
        bins.iter().map(|b| b.abs()).sum::<f32>() / n as f32,
    ))
}
fn compare(m: &Encoder, data: &mix::Mix, c: &mut Candidate) -> Run<bool> {
    let mut ok = true;
    for (i, lang) in ["fa", "nl", "en"].iter().enumerate() {
        for (name, set) in [
            ("general", &data.dev[i][..]),
            ("informal", &data.informal[i][..128]),
        ] {
            let before = measure(m, &mut Adjustment::identity(m), set)?;
            let after = measure(m, &mut c.heads[i], set)?;
            let n: usize = set.iter().map(|s| s.positions.len()).sum();
            println!("{lang} {name} n={n} base={before:?} candidate={after:?}");
            ok &= after.0 >= before.0 && after.1 <= before.1;
        }
    }
    println!("step={} no_regression={ok} promoted=false", c.step);
    Ok(ok)
}
fn main() -> Run<()> {
    let (model, v) = selected::load()?;
    let args: Vec<_> = std::env::args().skip(1).collect();
    let run = identity();
    println!("base={BASE} digest={START} run={run}");
    let mut c = match args.as_slice() {
        [mode] if mode == "--train" => Candidate {
            run: run.clone(),
            step: 0,
            heads: std::array::from_fn(|_| Adjustment::identity(&model)),
        },
        [mode, n, sha] if mode == "--resume" || mode == "--verify" => {
            restore(n.parse()?, sha, &run)?
        }
        _ => return Err("use --train, --verify STEP SHA or --resume STEP SHA".into()),
    };
    let data = mix::load(&v)?;
    if args[0] == "--verify" {
        compare(&model, &data, &mut c)?;
        return Ok(());
    }
    if c.step == 0 {
        create_local(&format!("mixed-{}.run", &run[..16]), run.as_bytes())?;
    }
    let now = Instant::now();
    let mut peak = 0f32;
    while c.step < mix::STEPS {
        let mut losses = [0.; 3];
        for (i, head) in c.heads.iter_mut().enumerate() {
            let batch = data.batch(i, c.step, &v)?;
            let stat = head.step(&model, &batch, 0.005)?;
            losses[i] = stat.loss;
            peak = peak.max(stat.gradient);
        }
        c.step += 1;
        if c.step <= 3 || c.step.is_multiple_of(10) {
            println!(
                "step={} per_language={} losses={losses:?} peak_grad={peak} elapsed={:.2}",
                c.step,
                c.step * 8,
                now.elapsed().as_secs_f32()
            );
        }
        if c.step == 1 || c.step.is_multiple_of(250) {
            snapshot(&c)?;
        }
        if c.step.is_multiple_of(2500) {
            compare(&model, &data, &mut c)?;
        }
    }
    Ok(())
}
