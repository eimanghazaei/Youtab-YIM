//! Bounded JSON I/O with redacted errors.
use crate::{
    compiler::{annotate, compile},
    contract::*,
};
use std::io::{Read, Write};

/// One JSON document, at most one MiB, from standard input.
pub fn run(reader: impl Read, mut writer: impl Write) -> Result<(), &'static str> {
    const LIMIT: u64 = 1 << 20;
    let mut bytes = Vec::new();
    reader
        .take(LIMIT + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "read failed")?;
    if bytes.len() as u64 > LIMIT {
        return Err("input too large");
    }
    let plan = match serde_json::from_slice::<SemanticIr>(&bytes) {
        Ok(ir) => ir,
        Err(_) => {
            annotate(serde_json::from_slice::<Annotation>(&bytes).map_err(|_| "invalid input")?)?
        }
    };
    let output = compile(plan)?;
    serde_json::to_writer(&mut writer, &output).map_err(|_| "write failed")?;
    writeln!(writer).map_err(|_| "write failed")
}
