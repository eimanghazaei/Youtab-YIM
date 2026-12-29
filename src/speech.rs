//! FP32 prediction and joiner layers for the pinned fa and en-fa masters.
//! Callers must supply actual encoder outputs for ASR. No transcript is fabricated.
use crate::checkpoint::Master;
type Checked<T> = Result<T, &'static str>;

fn linear(master: &Master, name: &str, x: &[f32], bias: bool) -> Checked<Vec<f32>> {
    let w = master
        .tensor(&format!("{name}.weight"))
        .ok_or("projection")?;
    let &[rows, cols] = w.shape() else {
        return Err("projection rank");
    };
    if cols != x.len() || cols == 0 {
        return Err("projection dimension");
    }
    let mut out = if bias {
        master
            .tensor(&format!("{name}.bias"))
            .ok_or("projection bias")?
            .values()
            .to_vec()
    } else {
        vec![0.; rows]
    };
    if out.len() != rows {
        return Err("bias size");
    }
    for (result, row) in out.iter_mut().zip(w.values().chunks_exact(cols)) {
        *result += row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
        if !result.is_finite() {
            return Err("projection overflow");
        }
    }
    Ok(out)
}

/// Compute the 512-dimensional predictor state from exactly one context.
/// None denotes left padding. Zero denotes the learned blank symbol.
pub fn predict(master: &Master, tokens: &[Option<usize>]) -> Checked<Vec<f32>> {
    let table = master
        .tensor("decoder.embedding.weight")
        .ok_or("embedding")?;
    let first = master.tensor("decoder.conv.weight").ok_or("convolution")?;
    let second = master.tensor("decoder.conv2_dw.weight");
    let (width, steps) = if second.is_some() { (3, 4) } else { (2, 1) };
    if tokens.len() != width + steps - 1
        || first.shape() != [512, 4, width]
        || table.shape().get(1) != Some(&512)
        || tokens.iter().flatten().any(|&i| i >= table.shape()[0])
    {
        return Err("predictor context");
    }
    let mut hidden = vec![0.; 512 * steps];
    for (channel, row) in hidden.chunks_exact_mut(steps).enumerate() {
        for (t, activation) in row.iter_mut().enumerate() {
            let mut sum = 0.;
            for c in 0..4 {
                for k in 0..width {
                    if let Some(id) = tokens[t + k] {
                        let x = table.values()[id * 512 + channel / 4 * 4 + c];
                        sum += x * first.values()[(channel * 4 + c) * width + k];
                    }
                }
            }
            *activation = sum.max(0.);
        }
    }
    let Some(depthwise) = second else {
        return Ok(hidden);
    };
    if depthwise.shape() != [512, 1, 4] {
        return Err("depthwise shape");
    }
    let mut conv = master
        .tensor("decoder.conv2_dw.bias")
        .ok_or("bias")?
        .values()
        .to_vec();
    for ((value, x), w) in conv
        .iter_mut()
        .zip(hidden.as_chunks::<4>().0)
        .zip(depthwise.values().as_chunks::<4>().0)
    {
        *value += x.iter().zip(w).map(|(a, b)| a * b).sum::<f32>();
    }
    let projected = linear(master, "decoder.conv2_in", &conv, true)?;
    let (values, gates) = projected.split_at(256);
    let gated: Vec<_> = values
        .iter()
        .zip(gates)
        .map(|(x, g)| x * g / (1. + (-g).exp()))
        .collect();
    let mut residual = linear(master, "decoder.conv2_out", &gated, false)?;
    let gain = master
        .tensor("decoder.conv2_gate.g")
        .ok_or("gate")?
        .values()[0];
    for (y, channel) in residual.iter_mut().zip(hidden.as_chunks::<4>().0) {
        *y = channel[3] + gain * (*y);
    }
    if residual.iter().any(|v| !v.is_finite()) {
        return Err("predictor overflow");
    }
    Ok(residual)
}

/// Output distributions before softmax. Only the Persian pack has duration logits.
pub struct Scores {
    pub tokens: Vec<f32>,
    pub durations: Option<Vec<f32>>,
}

/// Join a 512-element acoustic state and a prediction state into vocabulary logits.
pub fn join(master: &Master, encoder: &[f32], decoder: &[f32]) -> Checked<Scores> {
    let mut acoustic = linear(master, "joiner.encoder_proj", encoder, true)?;
    let prediction = linear(master, "joiner.decoder_proj", decoder, true)?;
    for (a, b) in acoustic.iter_mut().zip(prediction) {
        let sum = *a + b;
        if !sum.is_finite() {
            return Err("joiner overflow");
        }
        *a = sum.tanh();
    }
    let tokens = linear(master, "joiner.output_linear", &acoustic, true)?;
    let durations = master
        .tensor("joiner.duration_linear.weight")
        .map(|_| linear(master, "joiner.duration_linear", &acoustic, true))
        .transpose()?;
    Ok(Scores { tokens, durations })
}
