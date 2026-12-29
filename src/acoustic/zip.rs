//! English Zipformer with dual attention, causal and chunk convolutions.
use super::{
    attention::{compact, Attention},
    *,
};
use ndarray::Axis;

pub(super) fn normalize(w: Weights, key: &str, x: &mut Mat) -> Result<()> {
    let bias = w.get(&format!("{key}.bias"))?;
    let scale = w.scalar(&format!("{key}.log_scale"))?.exp();
    for mut row in x.rows_mut() {
        let ms = row
            .iter()
            .zip(bias)
            .map(|(v, b)| (v - b).powi(2))
            .sum::<f32>()
            / bias.len() as f32;
        row *= scale / ms.sqrt();
    }
    Ok(())
}

fn blend(x: &mut Mat, original: &Mat, scale: &[f32]) {
    for ((i, j), v) in x.indexed_iter_mut() {
        let base = original[[i, j]];
        *v = base + (*v - base) * scale[j];
    }
}

fn downsample(x: &Mat, logits: &[f32]) -> Result<Mat> {
    let mut weights = logits.to_vec();
    softmax(&mut weights)?;
    let rate = weights.len();
    Ok(Mat::from_shape_fn(
        (x.nrows().div_ceil(rate), x.ncols()),
        |(i, j)| {
            weights
                .iter()
                .enumerate()
                .map(|(k, a)| a * x[[(i * rate + k).min(x.nrows() - 1), j]])
                .sum()
        },
    ))
}

fn convolution(w: Weights, key: &str, x: &mut Mat, chunk: usize) -> Result<()> {
    let z = w.linear(&format!("{key}.in_proj"), x)?;
    let (t, d) = x.dim();
    let v = Mat::from_shape_fn((t, d), |(i, j)| z[[i, j]] * sigmoid(z[[i, j + d]]));
    let get = |name: &str| w.get(&format!("{key}.depthwise_conv.{name}"));
    let cw = get("causal_conv.weight")?;
    let cb = get("causal_conv.bias")?;
    let fw = get("chunkwise_conv.weight")?;
    let fb = get("chunkwise_conv.bias")?;
    let gain = get("chunkwise_conv_scale")?;
    let k = fw.len() / d;
    let r = k / 2;
    let y = Mat::from_shape_fn((t, d), |(i, j)| {
        let mut history = cb[j];
        for lag in 0..=r.min(i) {
            history += v[[i - lag, j]] * cw[j * (r + 1) + r - lag];
        }
        let mut local = fb[j];
        let offset = i % chunk;
        let remain = (chunk - offset).min(t - i);
        for u in r.saturating_sub(offset)..k.min(r + remain) {
            local += v[[i + u - r, j]] * fw[j * k + u];
        }
        let mut scale = 1.;
        if offset < k {
            scale += gain[j * k + offset];
        }
        if remain <= k {
            scale += gain[(d + j) * k + k - remain];
        }
        right(history + local * scale)
    });
    *x += &w.linear(&format!("{key}.out_proj"), &y)?;
    Ok(())
}

fn layer(
    w: Weights,
    key: &str,
    x: &mut Mat,
    basis: &Mat,
    heads: usize,
    chunk: usize,
) -> Result<()> {
    let original = x.clone();
    let qkp = w.linear(&format!("{key}.self_attn_weights.in_proj"), x)?;
    let pos = basis.dot(
        &w.matrix(&format!("{key}.self_attn_weights.linear_pos.weight"), 48)?
            .t(),
    );
    let a = Attention::new(&qkp, &pos, heads, chunk)?;
    w.feed(&format!("{key}.feed_forward1"), x, left)?;
    let z = w.linear(&format!("{key}.nonlin_attention.in_proj"), x)?;
    let d = z.ncols() / 3;
    let v = Mat::from_shape_fn((x.nrows(), d), |(i, j)| z[[i, j]].tanh() * z[[i, d + j]]);
    let gate = a.nonlinear(&v) * z.slice_axis(Axis(1), (2 * d..).into());
    *x += &w.linear(&format!("{key}.nonlin_attention.out_proj"), &gate)?;
    for pass in 1..=2 {
        let prefix = format!("{key}.self_attn{pass}");
        let v = w.linear(&format!("{prefix}.in_proj"), x)?;
        *x += &w.linear(&format!("{prefix}.out_proj"), &a.mix(&v))?;
        convolution(w, &format!("{key}.conv_module{pass}"), x, chunk)?;
        w.feed(&format!("{key}.feed_forward{}", pass + 1), x, left)?;
        if pass == 1 {
            blend(
                x,
                &original,
                w.get(&format!("{key}.bypass_mid.bypass_scale"))?,
            );
        } else {
            normalize(w, &format!("{key}.norm"), x)?;
            blend(x, &original, w.get(&format!("{key}.bypass.bypass_scale"))?);
        }
    }
    Ok(())
}

pub(super) fn forward(w: Weights, mut x: Mat, context: Context) -> Result<Mat> {
    let t = x.nrows();
    let mut output = Mat::zeros((t, 512));
    let stacks = [
        (192, 2, 1, 4),
        (256, 2, 2, 4),
        (384, 3, 4, 4),
        (512, 3, 8, 8),
        (384, 3, 4, 4),
        (256, 2, 2, 4),
    ];
    for (index, (width, layers, rate, heads)) in stacks.into_iter().enumerate() {
        let name = format!("encoder.encoders.{index}");
        let input = Mat::from_shape_fn((t, width), |(i, j)| {
            x.get((i, j)).copied().unwrap_or_default()
        });
        let (prefix, mut h) = if rate == 1 {
            (name.clone(), input.clone())
        } else {
            (
                format!("{name}.encoder"),
                downsample(&input, w.get(&format!("{name}.downsample.bias"))?)?,
            )
        };
        let basis = compact(h.nrows());
        let chunk = context.window(h.nrows(), rate);
        for i in 0..layers {
            layer(
                w,
                &format!("{prefix}.layers.{i}"),
                &mut h,
                &basis,
                heads,
                chunk,
            )?;
        }
        if rate == 1 {
            x = h;
        } else {
            x = Mat::from_shape_fn(input.dim(), |(i, j)| h[[i / rate, j]]);
            blend(
                &mut x,
                &input,
                w.get(&format!("{name}.out_combiner.bypass_scale"))?,
            );
        }
        // Later, narrower stacks replace only their own channels.
        output.slice_axis_mut(Axis(1), (..width).into()).assign(&x);
    }
    downsample(&output, w.get("encoder.downsample_output.bias")?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeat_incomplete_group() {
        let x = ndarray::array![[1.], [3.], [9.]];
        assert_eq!(
            downsample(&x, &[0., 0.]).unwrap(),
            ndarray::array![[2.], [9.]]
        );
    }
}
