//! Offline interpretation only. No compiler, approval, or executor is available.
use std::io::{self, Read};
use yim::{
    contract::{Request, Source},
    understanding::{Analyzer, Reference},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut raw = vec![];
    io::stdin().lock().take(16385).read_to_end(&mut raw)?;
    if raw.len() > 16384 {
        return Err("input limit".into());
    }
    let r: Request = serde_json::from_slice(&raw).map_err(|_| "invalid request")?;
    let Source::Text { text } = r.source else {
        return Err("text required".into());
    };
    if r.version != "1.0" {
        return Err("version".into());
    }
    let frames = match std::env::args().nth(1).as_deref() {
        None => Analyzer::open(r.language)?.parse(&text, true)?,
        // Closed-set ablation only. This returns the unchanged head decisions without safety routing.
        Some("--fields-only") => Reference::open(r.language)?.fields_only(&text)?,
        Some("--reference") => Reference::open(r.language)?.parse(&text, true)?,
        _ => return Err("unknown mode".into()),
    };
    serde_json::to_writer(io::stdout().lock(), &frames)?;
    Ok(())
}
