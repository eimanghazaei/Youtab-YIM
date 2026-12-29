//! Shape-bound binary FP32 snapshots. The expected digest must come from
//! trusted experiment metadata. Persist the exact corpus and vocabulary ID.
use super::*;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};

impl Encoder {
    /// Save model, Adam state and RNG without opening caller-controlled paths.
    pub fn save(&self, mut output: impl Write, run: [u8; 32]) -> Checked<[u8; 32]> {
        let mut hasher = Sha256::new();
        let mut emit = |bytes: &[u8]| -> Checked<()> {
            output.write_all(bytes).map_err(|_| "write snapshot")?;
            hasher.update(bytes);
            Ok(())
        };
        emit(b"YIMMLM01")?;
        emit(&run)?;
        emit(&[self.shape as u8])?;
        emit(&self.step.to_le_bytes())?;
        emit(&self.random.0.to_le_bytes())?;
        let mut buf = Vec::with_capacity(65536);
        for m in self.weights.iter().chain(&self.first).chain(&self.second) {
            for value in m {
                if !value.is_finite() {
                    return Err("invalid parameter");
                }
                buf.extend(value.to_le_bytes());
                if buf.len() == 65536 {
                    emit(&buf)?;
                    buf.clear();
                }
            }
        }
        emit(&buf)?;
        Ok(hasher.finalize().into())
    }

    /// Restore only the specified architecture, run and SHA-256 digest.
    pub fn resume(
        shape: Shape,
        mut reader: impl Read,
        run: [u8; 32],
        digest: [u8; 32],
    ) -> Checked<Self> {
        let mut head = [0; 53];
        reader.read_exact(&mut head).map_err(|_| "short header")?;
        if &head[..8] != b"YIMMLM01" || head[8..40] != run || head[40] != shape as u8 {
            return Err("snapshot identity");
        }
        let step = u32::from_le_bytes(head[41..45].try_into().map_err(|_| "step")?);
        if step > 1_000_000 {
            return Err("step limit");
        }
        let mut hasher = Sha256::new();
        hasher.update(head);
        let mut model = Self::new(shape, 0);
        model.step = step;
        model.random.0 = u64::from_le_bytes(head[45..].try_into().map_err(|_| "rng")?);
        let mut buf = vec![0; 65536];
        for m in model
            .weights
            .iter_mut()
            .chain(&mut model.first)
            .chain(&mut model.second)
        {
            for chunk in m.as_slice_mut().ok_or("snapshot layout")?.chunks_mut(16384) {
                let data = &mut buf[..chunk.len() * 4];
                reader
                    .read_exact(data)
                    .map_err(|_| "truncated parameters")?;
                hasher.update(&*data);
                for (p, b) in chunk.iter_mut().zip(data.as_chunks::<4>().0) {
                    *p = f32::from_le_bytes(*b);
                    if !p.is_finite() {
                        return Err("invalid parameter");
                    }
                }
            }
        }
        if reader.read(&mut [0]).map_err(|_| "read snapshot")? != 0
            || hasher.finalize()[..] != digest
        {
            return Err("snapshot integrity");
        }
        Ok(model)
    }
}
