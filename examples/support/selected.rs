//! The selected model is always an authenticated, original FP32 branch.
use super::support::{local_path, Run};
use std::fs::File;
use std::io::{BufReader, Read};
use yim::{
    mlm::{Encoder, Shape},
    unigram::Unigram,
};
const FULL: &str = "99a6690a79a8054733f833b68ad5ca9c0a7fdca35633f9a720d5b0a72d9b40ae";
pub const BASE: u32 = 1500;
pub const START: &str = "9ad725e580968ff2196b74f76f1c3b2378d844d98c99d075db9d67f117a48094";
pub fn digest(s: &str) -> Run<[u8; 32]> {
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("digest".into());
    }
    let mut d = [0; 32];
    for (i, b) in d.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16)?;
    }
    Ok(d)
}

pub fn reader(name: &str, limit: u64) -> Run<BufReader<File>> {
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

pub fn load() -> Run<(Encoder, Unigram)> {
    let mut raw = vec![];
    reader("full-99a6690a79a80547.vocab.json", 4 << 20)?
        .take(4 << 20)
        .read_to_end(&mut raw)?;
    let v = Unigram::restore(
        &raw,
        digest("8dc07c77f535cc30d2712c8acb98912e67659ba42024762234c9ef605e1cc2ac")?,
    )?;
    let key = format!("full-{}-{BASE:06}.ckpt", &FULL[..16]);
    let m = Encoder::resume(
        Shape::Section4,
        reader(&key, 700_000_000)?,
        digest(FULL)?,
        digest(START)?,
    )?;
    if m.step() != BASE {
        return Err("parent step".into());
    }
    Ok((m, v))
}
