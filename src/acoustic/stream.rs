//! Explicit language selection and offline recognition on the bilingual master.
use super::*;
use crate::{audio::Frontend, checkpoint::load};

/// Load the bilingual default or select the standalone Persian model explicitly.
pub struct Recognizer(Master);
impl Recognizer {
    /// Load and verify the original en-fa tensors once.
    pub fn load() -> Result<Self> {
        Ok(Self(load("en-fa")?))
    }
    /// Use the original Persian Zapformer with greedy streaming and beam file search.
    pub fn persian() -> Result<Self> {
        Ok(Self(load("fa")?))
    }
    /// Transcribe a complete mono PCM utterance with bidirectional attention.
    pub fn file(&self, language: Language, rate: u32, pcm: &[i16]) -> Result<Transcript> {
        let mut f = Frontend::default();
        let mut frames = f.push(rate, pcm)?;
        frames.extend(f.finish()?);
        let states = encode(&self.0, &frames, language, Context::File)?;
        if self.0.pieces.len() == 1056 {
            decode_persian_beam(&self.0, &states)
        } else {
            decode(&self.0, &states, language)
        }
    }
    /// Begin a single utterance of at most 30 seconds.
    pub fn stream(&self, language: Language) -> Stream<'_> {
        Stream {
            model: &self.0,
            language,
            front: Frontend::default(),
            frames: Vec::new(),
            stable: Vec::new(),
        }
    }
}

/// A bounded streaming reference. It recomputes prefixes on demand, so
/// applications can control the preview cadence independently of PCM delivery.
pub struct Stream<'a> {
    model: &'a Master,
    language: Language,
    front: Frontend,
    frames: Vec<Features>,
    stable: Vec<[f32; 512]>,
}

impl Stream<'_> {
    /// Append audio without running the network or duplicating previous previews.
    pub fn push(&mut self, rate: u32, pcm: &[i16]) -> Result<()> {
        self.frames.extend(self.front.push(rate, pcm)?);
        Ok(())
    }
    /// Return the cumulative transcript only when new complete chunks are ready.
    /// Three rows of ConvNeXt lookahead are required before exposing a chunk.
    pub fn preview(&mut self) -> Result<Option<Transcript>> {
        let complete = self.frames.len().saturating_sub(13) / 32;
        let n = complete * 8;
        if n <= self.stable.len() {
            return Ok(None);
        }
        let y = encode(
            self.model,
            &self.frames[..13 + 32 * complete],
            self.language,
            Context::Chunked,
        )?;
        self.stable.extend_from_slice(&y[self.stable.len()..n]);
        decode(self.model, &self.stable, self.language).map(Some)
    }
    /// Flush the last partial chunk and consume the stream.
    pub fn finish(mut self) -> Result<Transcript> {
        self.frames.extend(self.front.finish()?);
        let states = encode(self.model, &self.frames, self.language, Context::Chunked)?;
        self.stable.extend_from_slice(&states[self.stable.len()..]);
        decode(self.model, &self.stable, self.language)
    }
}
