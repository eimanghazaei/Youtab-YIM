//! Relative-position attention shared by the two acoustic architectures.
use super::*;
use ndarray::Axis;

pub(super) fn compact(t: usize) -> Mat {
    let mut basis = Mat::zeros((2 * t - 1, 48));
    let root = 48f32.sqrt();
    for (i, mut row) in basis.outer_iter_mut().enumerate() {
        let lag = i as f32 - (t - 1) as f32;
        let compressed = root * lag.signum() * ((lag.abs() + root).ln() - root.ln());
        let angle = (compressed * std::f32::consts::TAU / 48.).atan();
        for j in 0..24 {
            let (sin, cos) = (angle * (j + 1) as f32).sin_cos();
            row[2 * j] = cos;
            row[2 * j + 1] = sin;
        }
        row[47] = 1.;
    }
    basis
}

/// Integrate triangular frequency bands. Compute constants in f64 to
/// avoid cancellation around zero, then use FP32 for all model products.
pub(super) fn angular(t: usize) -> Mat {
    let f: [f64; 64] =
        std::array::from_fn(|i| std::f64::consts::PI * 0.001 * (1001f64.powf(i as f64 / 63.) - 1.));
    let mut basis = Mat::zeros((2 * t - 1, 128));
    for k in 0..64 {
        let l = f[k.max(1)] - f[k.max(1) - 1];
        let r = f[k.min(62) + 1] - f[k.min(62)];
        basis[[t - 1, k]] = 1.;
        for distance in 1..t {
            let dt = distance as f64;
            let (a, b) = (dt * f[k]).sin_cos();
            let (al, bl) = (dt * (f[k] + l)).sin_cos();
            let (ar, br) = (dt * (f[k] - r)).sin_cos();
            let scale = 2. / ((l + r) * dt * dt);
            let re = (((b - bl) / l + (b - br) / r) * scale) as f32;
            let im = (((a - al) / l + (a - ar) / r) * scale) as f32;
            basis[[t - 1 + distance, k]] = re;
            basis[[t - 1 - distance, k]] = re;
            basis[[t - 1 + distance, 64 + k]] = im;
            basis[[t - 1 - distance, 64 + k]] = -im;
        }
    }
    basis
}

pub(super) struct Attention(Vec<Mat>);
impl Attention {
    pub(super) fn new(qkp: &Mat, relative: &Mat, heads: usize, chunk: usize) -> Result<Self> {
        let t = qkp.nrows();
        let dim = (qkp.ncols() / heads - 4) / 2;
        let scale = if dim == 48 { 1. / 48f32.sqrt() } else { 1. };
        let mut maps = Vec::with_capacity(heads);
        for h in 0..heads {
            let lo = h * dim;
            let mid = heads * dim + lo;
            let end = 2 * heads * dim + 4 * h;
            let q = qkp.slice_axis(Axis(1), (lo..lo + dim).into());
            let k = qkp.slice_axis(Axis(1), (mid..mid + dim).into());
            let p = qkp.slice_axis(Axis(1), (end..end + 4).into());
            let pos = relative.slice_axis(Axis(1), (4 * h..4 * h + 4).into());
            let mut a = Mat::zeros((t, t));
            for start in (0..t).step_by(chunk) {
                let stop = (start + chunk).min(t);
                let first = start.saturating_sub(8 * chunk);
                let mut block = a.slice_axis_mut(Axis(0), (start..stop).into());
                block.slice_axis_inplace(Axis(1), (first..stop).into());
                ndarray::linalg::general_mat_mul(
                    scale,
                    &q.slice_axis(Axis(0), (start..stop).into()),
                    &k.slice_axis(Axis(0), (first..stop).into()).t(),
                    0.,
                    &mut block,
                );
                for (i, mut row) in block.outer_iter_mut().enumerate() {
                    let offset = t - 1 + first - (start + i);
                    let v = p.row(start + i);
                    for (j, score) in row.iter_mut().enumerate() {
                        let r = pos.row(offset + j);
                        *score += v[0] * r[0] + v[1] * r[1] + v[2] * r[2] + v[3] * r[3];
                    }
                    softmax(row.as_slice_mut().ok_or("attention row")?)?;
                }
            }
            maps.push(a);
        }
        Ok(Self(maps))
    }
    pub(super) fn mix(&self, values: &Mat) -> Mat {
        let d = values.ncols() / self.0.len();
        let mut output = Mat::zeros(values.dim());
        for (i, weights) in self.0.iter().enumerate() {
            let channels = (i * d..(i + 1) * d).into();
            ndarray::linalg::general_mat_mul(
                1.,
                weights,
                &values.slice_axis(Axis(1), channels),
                0.,
                &mut output.slice_axis_mut(Axis(1), channels),
            );
        }
        output
    }
    pub(super) fn nonlinear(&self, x: &Mat) -> Mat {
        self.0[0].dot(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn position_and_chunk_boundaries() {
        let a = angular(3);
        assert_eq!(a[[2, 27]], 1.);
        assert_eq!(a[[1, 70]], -a[[3, 70]]);
        let scores = Attention::new(&Mat::zeros((20, 68)), &Mat::zeros((39, 4)), 1, 2).unwrap();
        let mut x = Mat::zeros((20, 1));
        x[[19, 0]] = 18.;
        x[[0, 0]] = 2.;
        let y = scores.mix(&x);
        assert_eq!(y[[0, 0]], 1.);
        assert_eq!(y[[17, 0]], 2. / 18.);
        assert_eq!(y[[18, 0]], 1.);
    }
}
