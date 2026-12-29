//! Persian Zapformer v10. Stacks project grouped frames and reuse the
//! transpose for the residual path back to the original time resolution.
use super::{
    attention::{angular, Attention},
    *,
};
use ndarray::Axis;

fn rms(w: Weights, key: &str, x: &mut Mat) -> Result<()> {
    let eps = w.scalar(&format!("{key}.eps"))?.powi(2).max(1e-12);
    let scale = w.scalar(&format!("{key}.scale"))?;
    for mut row in x.rows_mut() {
        let factor = scale / (row.dot(&row) / row.len() as f32 + eps).sqrt();
        row *= factor;
    }
    Ok(())
}

fn causal_norm(w: Weights, key: &str, x: &mut Mat) -> Result<()> {
    let scalar = |name: &str| w.scalar(&format!("{key}.norm.{name}"));
    let ballast = 100. * scalar("ballast_frames")?.abs();
    let mut sum = ballast * scalar("ballast_rms")?.powi(2);
    let scale = scalar("scale")?;
    let offset = scalar("offset")?;
    for (i, mut row) in x.outer_iter_mut().enumerate() {
        sum += row.dot(&row) / row.len() as f32;
        let factor = scale * ((ballast + (i + 1) as f32) / sum.max(1e-12)).sqrt() + offset;
        row.mapv_inplace(|v| (v * factor).clamp(-5., 5.));
    }
    Ok(())
}

fn gated_output(
    w: Weights,
    key: &str,
    mut y: Mat,
    values: &Mat,
    gate: ndarray::ArrayView2<f32>,
    conv: bool,
) -> Result<Mat> {
    let weights = w.get(&format!("{key}.weighted_mean.weights"))?;
    let mut sum = vec![0.; values.ncols()];
    for ((i, j), v) in y.indexed_iter_mut() {
        sum[j] += values[[i, j]];
        *v = (*v + weights[j] * sum[j] / (i + 1) as f32) * sigmoid(gate[[i, j]]);
        if conv {
            *v *= sigmoid(*v);
        }
    }
    w.linear(&format!("{key}.out_proj"), &y)
}

fn convolution(w: Weights, key: &str, x: &Mat) -> Result<Mat> {
    let z = w.linear(&format!("{key}.in_proj"), &(x * 3.))?;
    let d = x.ncols();
    let v = z.slice_axis(Axis(1), (..d).into()).to_owned();
    let depth = w.matrix(&format!("{key}.depthwise_conv.weight"), 31)?;
    let y = Mat::from_shape_fn(x.dim(), |(i, j)| {
        (0..=i.min(30))
            .map(|k| v[[i - k, j]] * depth[[j, 30 - k]])
            .sum()
    });
    gated_output(w, key, y, &v, z.slice_axis(Axis(1), (d..).into()), true)
}

fn attend(
    w: Weights,
    key: &str,
    mut before: Mat,
    x: &Mat,
    basis: &Mat,
    chunk: usize,
) -> Result<Mat> {
    rms(w, &format!("{key}.in_norm"), &mut before)?;
    let qkp = w.linear(&format!("{key}.qkp_in_proj"), &before)?;
    let pos = basis.dot(&w.matrix(&format!("{key}.rel_pos.weight"), 128)?.t());
    let a = Attention::new(&qkp, &pos, 4, chunk)?;
    let z = w.linear(&format!("{key}.vg_in_proj"), x)?;
    let v = Mat::from_shape_fn((x.nrows(), 256), |(i, j)| {
        z[[i, j]] * sigmoid(z[[i, 256 + j]])
    });
    gated_output(
        w,
        key,
        a.mix(&v),
        &v,
        z.slice_axis(Axis(1), (512..).into()),
        false,
    )
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn projection_scale(width: usize) -> f32 {
    (1.0 / (0.3 * (width as f64).sqrt())) as f32
}

pub(super) fn forward(w: Weights, mut x: Mat, context: Context) -> Result<Mat> {
    let t = x.nrows();
    let padded = t.next_multiple_of(4);
    x = Mat::from_shape_fn((padded, 256), |(i, j)| x[[i.min(t - 1), j]]);
    for (index, (rate, layers)) in [(1, 3), (2, 4), (4, 12), (2, 4)].into_iter().enumerate() {
        let stack = format!("encoder.encoders.{index}");
        // Training-layout OrthogonalLinear stores physical weights. The
        // runtime uses W / (0.3 * sqrt(fan_in)) in both directions.
        let physical = w.matrix(&format!("{stack}.proj.weight"), 256 * rate)?;
        let projection = &physical * projection_scale(physical.ncols());
        let grouped = x
            .view()
            .into_shape_with_order((padded / rate, 256 * rate))
            .map_err(|_| "stack layout")?;
        let mut h = grouped.dot(&projection.t());
        let scales = w.get(&format!("{stack}.residual_scales"))?;
        let mut skip = &h * scales[0];
        h *= w.scalar(&format!("{stack}.input_scale"))?;
        let basis = angular(h.nrows());
        let chunk = context.window(h.nrows(), rate);
        for l in 0..layers {
            let key = format!("{stack}.layers.{l}");
            let before = h.clone();
            w.feed(&format!("{key}.feed_forward1"), &mut h, silu)?;
            h += &attend(
                w,
                &format!("{key}.self_attn"),
                before.clone(),
                &h,
                &basis,
                chunk,
            )?;
            if index != 2 {
                h += &convolution(w, &format!("{key}.conv_module"), &h)?;
                w.feed(&format!("{key}.feed_forward2"), &mut h, silu)?;
            }
            h *= 0.25;
            h.scaled_add(0.75, &before);
            causal_norm(w, &key, &mut h)?;
            skip.scaled_add(scales[l + 1], &h);
        }
        let delta = skip.dot(&projection.view());
        x += &delta
            .into_shape_with_order((padded, 256))
            .map_err(|_| "residual layout")?;
    }
    let mut y = x
        .into_shape_with_order((padded / 2, 512))
        .map_err(|_| "output layout")?;
    y.slice_axis_inplace(Axis(0), (..t.div_ceil(2)).into());
    rms(w, "encoder.out_norm", &mut y)?;
    Ok(y)
}
