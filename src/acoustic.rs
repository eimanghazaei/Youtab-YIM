//! Offline FP32 TinyASR inference on verified training-layout tensors.
//! The bilingual pack supports both language rows.
mod attention;
mod beam;
pub use beam::decode_persian_beam;
mod embed;
mod stream;
pub use stream::{Recognizer, Stream};
#[cfg(test)]
mod validation;
mod zap;
mod zip;

use crate::{
    audio::Features,
    checkpoint::Master,
    speech::{join, predict},
};
use ndarray::{Array2, ArrayView1, ArrayView2};

type Mat = Array2<f32>;
type Result<T> = std::result::Result<T, &'static str>;

/// Explicit language, never inferred from caller text or guessed from audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Language {
    Persian,
    English,
}
impl Language {
    fn row(self, m: &Master) -> Result<usize> {
        match (self, m.pieces.len()) {
            (Self::Persian, 1056) | (Self::English, 2080) => Ok(0),
            (Self::Persian, 2080) => Ok(1),
            _ => Err("unsupported checkpoint language"),
        }
    }
}

/// File context or the checkpoint's 16-frame chunks with 128 frames of history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Context {
    File,
    Chunked,
}

impl Context {
    fn window(self, length: usize, rate: usize) -> usize {
        match self {
            Self::File => length,
            Self::Chunked => 16 / rate,
        }
    }
}

#[derive(Clone, Copy)]
struct Weights<'a>(&'a Master);

impl<'a> Weights<'a> {
    fn get(self, key: &str) -> Result<&'a [f32]> {
        self.0
            .tensor(key)
            .map(|t| t.values())
            .ok_or("missing encoder tensor")
    }
    fn scalar(self, key: &str) -> Result<f32> {
        match self.get(key)? {
            [v] => Ok(*v),
            _ => Err("expected scalar"),
        }
    }
    fn matrix(self, key: &str, width: usize) -> Result<ArrayView2<'a, f32>> {
        let data = self.get(key)?;
        ArrayView2::from_shape((data.len() / width, width), data).map_err(|_| "weight layout")
    }
    fn linear(self, key: &str, x: &Mat) -> Result<Mat> {
        let w = self.matrix(&format!("{key}.weight"), x.ncols())?;
        let mut y = x.dot(&w.t());
        let bias = self.get(&format!("{key}.bias"))?;
        if bias.len() != y.ncols() {
            return Err("bias width");
        }
        y += &ArrayView1::from(bias);
        Ok(y)
    }
    fn feed(self, key: &str, x: &mut Mat, activate: fn(f32) -> f32) -> Result<()> {
        let mut h = self.linear(&format!("{key}.in_proj"), x)?;
        h.mapv_inplace(activate);
        *x += &self.linear(&format!("{key}.out_proj"), &h)?;
        Ok(())
    }
}
fn sigmoid(v: f32) -> f32 {
    1. / (1. + (-v).exp())
}
fn softplus(v: f32) -> f32 {
    v.max(0.) + (-v.abs()).exp().ln_1p()
}
fn left(v: f32) -> f32 {
    softplus(v - 4.) - 0.08 * v - 0.035
}
fn right(v: f32) -> f32 {
    softplus(v - 1.) - 0.08 * v - 0.313_261_7
}
fn swash(v: f32) -> f32 {
    0.25 * softplus(4. * v - 1.) - 0.08 * v - 0.078_315_42
}

fn softmax(x: &mut [f32]) -> Result<()> {
    let peak = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.;
    for a in x.iter_mut() {
        *a = (*a - peak).exp();
        total += *a;
    }
    if !total.is_finite() || total <= 0. {
        return Err("invalid softmax");
    }
    for a in x {
        *a /= total;
    }
    Ok(())
}

fn validate(frames: &[Features]) -> Result<()> {
    if !(16..=3000).contains(&frames.len())
        || frames
            .iter()
            .flatten()
            .any(|v| !v.is_finite() || v.abs() > 100.)
    {
        return Err("invalid log-mel sequence");
    }
    Ok(())
}

/// Return 25 Hz acoustic states. Chunked mode evaluates a bounded utterance
/// with streaming attention masks. ConvNeXt still needs three frames of lookahead.
pub fn encode(
    master: &Master,
    frames: &[Features],
    language: Language,
    context: Context,
) -> Result<Vec<[f32; 512]>> {
    validate(frames)?;
    let w = Weights(master);
    let row = language.row(master)?;
    let persian = master.pieces.len() == 1056;
    let mut x = embed::forward(w, frames, persian)?;
    let rows = x.nrows().div_ceil(2);
    let d = x.ncols();
    x += &ArrayView1::from(&w.get("lang_embed.weight")?[row * d..(row + 1) * d]);
    let y = if persian {
        zap::forward(w, x, context)?
    } else {
        zip::forward(w, x, context)?
    };
    if y.dim() != (rows, 512) || y.iter().any(|v| !v.is_finite()) {
        return Err("invalid encoder state");
    }
    Ok(y.outer_iter()
        .map(|row| std::array::from_fn(|i| row[i]))
        .collect())
}

fn argmax(x: &[f32], start: usize) -> usize {
    (start..x.len()).fold(start, |a, b| if x[b] > x[a] { b } else { a })
}

/// A transducer result with the emitting frame for each token.
#[derive(Debug, PartialEq)]
pub struct Transcript {
    pub text: String,
    pub alignment: Vec<(usize, usize)>,
}

/// Decode shared, English (where present) and selected language blocks. Persian TDT uses
/// duration logits and a learned language vector. English uses RNN-T.
pub fn decode(master: &Master, states: &[[f32; 512]], language: Language) -> Result<Transcript> {
    if states.is_empty() || states.len() > 750 || states.iter().flatten().any(|v| !v.is_finite()) {
        return Err("invalid decoder input");
    }
    let allowed = 1056 + 1024 * language.row(master)?;
    let lang = master.tensor("lang_dec.weight");
    let mut history = vec![Some(0); if lang.is_some() { 6 } else { 2 }];
    let prediction = |history: &[_]| -> Result<Vec<f32>> {
        let mut y = predict(master, history)?;
        if let Some(table) = lang {
            for (a, b) in y.iter_mut().zip(table.values()) {
                *a += b;
            }
        }
        Ok(y)
    };
    let mut decoder = prediction(&history)?;
    let mut alignment = Vec::new();
    let mut t = 0;
    let mut run = 0;
    while t < states.len() {
        let scores = join(master, &states[t], &decoder)?;
        let id = argmax(&scores.tokens[..allowed], 0);
        let limit = if scores.durations.is_some() { 5 } else { 3 };
        let jump = scores
            .durations
            .map_or(usize::from(id == 0), |d| argmax(&d, usize::from(id == 0)));
        if id != 0 {
            history.rotate_left(1);
            *history.last_mut().ok_or("empty history")? = Some(id);
            decoder = prediction(&history)?;
            alignment.push((t, id));
        }
        run += 1;
        if jump > 0 || run >= limit {
            t += jump.max(1);
            run = 0;
        }
    }
    Ok(render(master, alignment))
}

fn render(master: &Master, alignment: Vec<(usize, usize)>) -> Transcript {
    let mut text = String::new();
    for &(_, id) in &alignment {
        let piece = &master.pieces[id];
        if !piece.starts_with('<') {
            text.push_str(piece)
        }
    }
    Transcript {
        text: text.replace('▁', " ").trim().to_owned(),
        alignment,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_finite_input() {
        assert!(validate(&[[0.; 80]; 15]).is_err());
        assert!(validate(&vec![[0.; 80]; 3001]).is_err());
        for v in [f32::NAN, f32::INFINITY, 101.] {
            assert!(validate(&[[v; 80]; 16]).is_err());
        }
        assert!(validate(&[[0.; 80]; 16]).is_ok());
        assert!(softmax(&mut [f32::INFINITY]).is_err());
    }
}
