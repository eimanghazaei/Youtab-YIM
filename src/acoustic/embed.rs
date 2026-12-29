//! Subsample along time and frequency, then apply residual ConvNeXt.
//! Each image row is one (time, frequency) location, channels contiguous.
use super::*;

struct Image {
    pixels: Mat,
    bins: usize,
}

impl Image {
    fn conv(&self, w: Weights, layer: usize, activation: fn(f32) -> f32) -> Result<Self> {
        let (step, stride, pad) = match layer {
            0 => (1, 1, 1),
            3 | 4 => (2, 2, 0),
            _ => (1, 2, 0),
        };
        let bins = (self.bins + 2 * pad - 3) / stride + 1;
        let time = (self.pixels.nrows() / self.bins - 3) / step + 1;
        let channels = self.pixels.ncols();
        let key = format!("encoder_embed.conv.{layer}");
        let bias = w.get(&format!("{key}.bias"))?;
        let kernels = w.matrix(&format!("{key}.weight"), 9 * channels)?;
        // Rearrange the spatial filters once, avoiding a full im2col allocation.
        let filters = Mat::from_shape_fn((channels * 9, bias.len()), |(i, j)| {
            kernels[[j, i % channels * 9 + i / channels]]
        });
        let mut pixels = Mat::zeros((time * bins, bias.len()));
        let src = self.pixels.as_slice().ok_or("image layout")?;
        for (block, mut output) in pixels
            .axis_chunks_iter_mut(ndarray::Axis(0), 256)
            .enumerate()
        {
            let mut patches = Mat::zeros((output.nrows(), channels * 9));
            for (r, mut patch) in patches.outer_iter_mut().enumerate() {
                let idx = block * 256 + r;
                let t = idx / bins * step;
                let f = idx % bins * stride;
                let row = patch.as_slice_mut().ok_or("patch layout")?;
                for u in 0..3 {
                    let lo = pad.saturating_sub(f);
                    let hi = 3.min(self.bins + pad - f);
                    let start = ((t + u) * self.bins + f + lo - pad) * channels;
                    row[(u * 3 + lo) * channels..(u * 3 + hi) * channels]
                        .copy_from_slice(&src[start..start + (hi - lo) * channels]);
                }
            }
            ndarray::linalg::general_mat_mul(1., &patches, &filters, 0., &mut output);
            output += &ArrayView1::from(bias);
            output.mapv_inplace(activation);
        }
        Ok(Self { pixels, bins })
    }

    fn residual(mut self, w: Weights, activation: fn(f32) -> f32) -> Result<Mat> {
        let name = "encoder_embed.convnext";
        let d = 128;
        let t = self.pixels.nrows() / self.bins;
        let filter = w
            .matrix(&format!("{name}.depthwise_conv.weight"), 49)?
            .t()
            .as_standard_layout()
            .to_owned();
        let bias = w.get(&format!("{name}.depthwise_conv.bias"))?;
        let mut values = Mat::zeros(self.pixels.dim());
        let src = self.pixels.as_slice().ok_or("input layout")?;
        for (i, mut pixel) in values.outer_iter_mut().enumerate() {
            let (time, f) = (i / self.bins, i % self.bins);
            let dst = pixel.as_slice_mut().ok_or("pixel layout")?;
            dst.copy_from_slice(bias);
            for u in 3usize.saturating_sub(time)..7.min(t + 3 - time) {
                for v in 3usize.saturating_sub(f)..7.min(self.bins + 3 - f) {
                    let offset = ((time + u - 3) * self.bins + f + v - 3) * d;
                    for ((a, b), c) in dst
                        .iter_mut()
                        .zip(&src[offset..offset + d])
                        .zip(filter.row(u * 7 + v))
                    {
                        *a += b * c;
                    }
                }
            }
        }
        let mut h = w.linear(&format!("{name}.pointwise_conv1"), &values)?;
        h.mapv_inplace(activation);
        self.pixels += &w.linear(&format!("{name}.pointwise_conv2"), &h)?;
        // The original output projection flattens channel before frequency.
        Ok(Mat::from_shape_fn((t, 19 * d), |(i, j)| {
            self.pixels[[i * 19 + j % 19, j / 19]]
        }))
    }
}

pub(super) fn forward(w: Weights, frames: &[Features], fa: bool) -> Result<Mat> {
    let mut image = Image {
        pixels: Mat::from_shape_vec((frames.len() * 80, 1), frames.as_flattened().to_vec())
            .map_err(|_| "features")?,
        bins: 80,
    };
    for layer in if fa { [0, 3, 5] } else { [0, 4, 7] } {
        image = image.conv(w, layer, if fa { swash } else { right })?;
    }
    let z = image.residual(w, if fa { swash } else { left })?;
    let mut x = w.linear("encoder_embed.out", &z)?;
    if fa {
        x *= 0.15;
    } else {
        zip::normalize(w, "encoder_embed.out_norm", &mut x)?;
    }
    Ok(x)
}
