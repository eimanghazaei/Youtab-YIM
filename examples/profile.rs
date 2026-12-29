//! Reproducible CPU component timings. Does not measure end-to-end inference.
use std::{hint::black_box, time::Instant};
use yim::{
    cli,
    retrieval::{Embedding, Index},
    text::features,
};
fn profile<T>(
    name: &str,
    mut work: impl FnMut() -> Result<T, &'static str>,
) -> Result<(), &'static str> {
    let mut samples = Vec::new();
    let started = Instant::now();
    black_box(work()?);
    let first = started.elapsed().as_micros();
    for _ in 0..200 {
        let start = Instant::now();
        black_box(work()?);
        samples.push(start.elapsed().as_nanos());
    }
    samples.sort_unstable();
    println!("{name}: first {first} us, warm p95 {} ns", samples[189]);
    Ok(())
}
fn main() -> Result<(), &'static str> {
    let mut index = Index::new("lexical-v1")?;
    for id in 0..1000 {
        let description = format!("invoice report payment number {id}");
        index.insert(
            &format!("cap.{id}"),
            &description,
            Embedding::new(&features(&description, true)?)?,
        )?;
    }
    let query = "invoice report payment number 42";
    let vector = Embedding::new(&features(query, true)?)?;
    profile("1000 item retrieval", || {
        index.search("lexical-v1", query, &vector)
    })?;
    for (language, example) in [
        ("fa", include_str!("payment-fa.json")),
        ("nl", include_str!("payment-nl.json")),
        ("en", include_str!("payment-en.json")),
        ("invoice", include_str!("invoice.json")),
    ] {
        profile(language, || {
            let mut out = Vec::new();
            cli::run(example.as_bytes(), &mut out)?;
            Ok(out)
        })?;
    }
    Ok(())
}
