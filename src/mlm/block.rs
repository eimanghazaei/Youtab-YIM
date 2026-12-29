//! Pre-norm bidirectional Transformer. Each sequence has its own attention
//! map. The backward pass uses the same dropout masks and inverse rotations.
use super::{Mat, Random};
use ndarray::{Axis, Slice};
fn normalize(x: &Mat, gain: &Mat) -> Mat {
    let mut y = x.clone();
    for mut row in y.rows_mut() {
        let rms = (row.dot(&row) / row.len() as f32 + 1e-5).sqrt();
        row /= rms;
        row *= &gain.row(0);
    }
    y
}

fn norm_grad(x: &Mat, gain: &Mat, dy: &Mat, dg: &mut Mat) -> Mat {
    let mut dx = dy.clone();
    for (i, mut row) in dx.outer_iter_mut().enumerate() {
        let src = x.row(i);
        let rms = (src.dot(&src) / src.len() as f32 + 1e-5).sqrt();
        dg.row_mut(0).scaled_add(1. / rms, &(&src * &row));
        row *= &gain.row(0);
        let s = row.dot(&src) / (src.len() as f32 * rms * rms);
        row.scaled_add(-s, &src);
        row /= rms;
    }
    dx
}

fn rotate(x: &mut Mat, width: usize, sign: f32) {
    let mut phases = vec![1.; width / 2];
    for (i, value) in phases.iter_mut().enumerate() {
        *value = 10000f32.powf(-((2 * i) as f32) / width as f32);
    }
    for (t, mut row) in x.outer_iter_mut().enumerate() {
        for i in (0..row.len()).step_by(2) {
            let (s, c) = (sign * t as f32 * phases[(i % width) / 2]).sin_cos();
            let a = row[i];
            let b = row[i + 1];
            row[i] = a * c - b * s;
            row[i + 1] = a * s + b * c;
        }
    }
}

fn attention(q: &Mat, k: &Mat, v: &Mat, heads: usize, ends: &[usize]) -> (Mat, Vec<Mat>) {
    let width = q.ncols() / heads;
    let mut y = Mat::zeros(q.dim());
    let mut maps = Vec::new();
    for h in 0..heads {
        let col = Slice::from(h * width..(h + 1) * width);
        let mut a = q
            .slice_axis(Axis(1), col)
            .dot(&k.slice_axis(Axis(1), col).t());
        a /= (width as f32).sqrt();
        // RoPE is relative, so shifting both endpoints by the same
        // packed offset preserves angles. Keep each softmax inside one row group.
        let mut start = 0;
        for &end in ends {
            for mut row in a.slice_axis_mut(Axis(0), (start..end).into()).rows_mut() {
                row.slice_axis_mut(Axis(0), (..start).into())
                    .fill(f32::NEG_INFINITY);
                row.slice_axis_mut(Axis(0), (end..).into())
                    .fill(f32::NEG_INFINITY);
            }
            start = end;
        }
        for mut row in a.rows_mut() {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            row.mapv_inplace(|n| (n - max).exp());
            let total = row.sum();
            row /= total;
        }
        y.slice_axis_mut(Axis(1), col)
            .assign(&a.dot(&v.slice_axis(Axis(1), col)));
        maps.push(a);
    }
    (y, maps)
}

fn attention_grad(c: &Cache, dy: &Mat) -> [Mat; 3] {
    let width = dy.ncols() / c.maps.len();
    let mut dq = Mat::zeros(dy.dim());
    let mut dk = dq.clone();
    let mut dv = dq.clone();
    for (h, a) in c.maps.iter().enumerate() {
        let col = Slice::from(h * width..(h + 1) * width);
        let delta = dy.slice_axis(Axis(1), col);
        dv.slice_axis_mut(Axis(1), col).assign(&a.t().dot(&delta));
        let mut da = delta.dot(&c.v.slice_axis(Axis(1), col).t());
        for (i, mut r) in da.outer_iter_mut().enumerate() {
            let p = a.row(i);
            let avg = r.dot(&p);
            r -= avg;
            r *= &p;
        }
        da /= (width as f32).sqrt();
        dq.slice_axis_mut(Axis(1), col)
            .assign(&da.dot(&c.k.slice_axis(Axis(1), col)));
        dk.slice_axis_mut(Axis(1), col)
            .assign(&da.t().dot(&c.q.slice_axis(Axis(1), col)));
    }
    rotate(&mut dq, width, -1.);
    rotate(&mut dk, width, -1.);
    [dq, dk, dv]
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

pub(super) struct Cache {
    input: Mat,
    n1: Mat,
    q: Mat,
    k: Mat,
    v: Mat,
    maps: Vec<Mat>,
    mixed: Mat,
    residual: Mat,
    n2: Mat,
    gate: Mat,
    value: Mat,
    hidden: Mat,
    drop1: Mat,
    drop2: Mat,
}

pub(super) fn forward(
    input: Mat,
    p: &[Mat],
    heads: usize,
    rng: &mut Random,
    training: bool,
    ends: &[usize],
) -> (Mat, Cache) {
    let mut mask = || {
        Mat::from_shape_fn(input.dim(), |_| {
            if !training {
                1.
            } else if rng.uniform() < 0.1 {
                0.
            } else {
                1. / 0.9
            }
        })
    };
    let drop1 = mask();
    let drop2 = mask();
    let n1 = normalize(&input, &p[0]);
    let mut q = n1.dot(&p[1]);
    let mut k = n1.dot(&p[2]);
    let v = n1.dot(&p[3]);
    let width = input.ncols() / heads;
    rotate(&mut q, width, 1.);
    rotate(&mut k, width, 1.);
    let (mixed, maps) = attention(&q, &k, &v, heads, ends);
    let residual = &input + mixed.dot(&p[4]) * &drop1;
    let n2 = normalize(&residual, &p[5]);
    let gate = n2.dot(&p[6]);
    let value = n2.dot(&p[7]);
    let hidden = gate.mapv(|v| v * sigmoid(v)) * &value;
    let output = &residual + hidden.dot(&p[8]) * &drop2;
    (
        output,
        Cache {
            input,
            n1,
            q,
            k,
            v,
            maps,
            mixed,
            residual,
            n2,
            gate,
            value,
            hidden,
            drop1,
            drop2,
        },
    )
}

pub(super) fn backward(c: Cache, p: &[Mat], g: &mut [Mat], dy: Mat) -> Mat {
    let d2 = &dy * &c.drop2;
    g[8] += &c.hidden.t().dot(&d2);
    let dh = d2.dot(&p[8].t());
    let dg = &dh
        * &c.value
        * c.gate.mapv(|v| {
            let s = sigmoid(v);
            s * (1. + v * (1. - s))
        });
    let dv = dh * c.gate.mapv(|v| v * sigmoid(v));
    g[6] += &c.n2.t().dot(&dg);
    g[7] += &c.n2.t().dot(&dv);
    let dn = dg.dot(&p[6].t()) + dv.dot(&p[7].t());
    let dr = dy + norm_grad(&c.residual, &p[5], &dn, &mut g[5]);
    let d1 = &dr * &c.drop1;
    g[4] += &c.mixed.t().dot(&d1);
    let mut dx = Mat::zeros(dr.dim());
    for (i, delta) in attention_grad(&c, &d1.dot(&p[4].t()))
        .into_iter()
        .enumerate()
    {
        g[i + 1] += &c.n1.t().dot(&delta);
        dx += &delta.dot(&p[i + 1].t());
    }
    dr + norm_grad(&c.input, &p[0], &dx, &mut g[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_sequences_are_isolated_in_both_directions() {
        let mut rng = Random(72);
        let p: Vec<_> = (0..9)
            .map(|i| {
                if i == 0 || i == 5 {
                    Mat::ones((1, 4))
                } else {
                    Mat::from_shape_fn((4, 4), |_| rng.uniform() - 0.5)
                }
            })
            .collect();
        let input = Mat::from_shape_fn((5, 4), |_| rng.uniform() - 0.5);
        let (y, c) = forward(input.clone(), &p, 2, &mut rng, false, &[2, 5]);
        let single = input.slice_axis(Axis(0), (2..).into()).to_owned();
        let (expected, _) = forward(single, &p, 2, &mut rng, false, &[3]);
        for (i, row) in expected.outer_iter().enumerate() {
            for j in 0..4 {
                assert!((y[[i + 2, j]] - row[j]).abs() < 1e-5);
            }
        }
        let mut g: Vec<_> = p.iter().map(|m| Mat::zeros(m.dim())).collect();
        let mut dy = Mat::zeros((5, 4));
        dy[[0, 0]] = 1.;
        let dx = backward(c, &p, &mut g, dy);
        assert!(dx
            .slice_axis(Axis(0), (2..).into())
            .iter()
            .all(|&x| x == 0.));
    }
    #[test]
    fn numerical_gradients_include_both_attention_directions() {
        let mut rng = Random(72);
        let mut p: Vec<_> = (0..9)
            .map(|i| {
                if i == 0 || i == 5 {
                    Mat::ones((1, 4))
                } else {
                    Mat::from_shape_fn((4, 4), |_| rng.uniform() - 0.5)
                }
            })
            .collect();
        let mut g: Vec<_> = p.iter().map(|m| Mat::zeros(m.dim())).collect();
        let input = Mat::from_shape_fn((3, 4), |_| rng.uniform() - 0.5);
        let dy = Mat::from_shape_fn((3, 4), |_| rng.uniform());
        let (_, cache) = forward(input.clone(), &p, 2, &mut rng, false, &[3]);
        let dx = backward(cache, &p, &mut g, dy.clone());
        let loss =
            |x: Mat, p: &[Mat]| (forward(x, p, 2, &mut Random(42), false, &[3]).0 * &dy).sum();
        for i in 0..9 {
            let mut plus = p[i][[0, 1]];
            plus += 0.001;
            p[i][[0, 1]] = plus;
            let a = loss(input.clone(), &p);
            p[i][[0, 1]] -= 0.002;
            let b = loss(input.clone(), &p);
            p[i][[0, 1]] += 0.001;
            assert!(((a - b) / 0.002 - g[i][[0, 1]]).abs() < 0.002);
        }
        let mut x = input;
        x[[2, 1]] += 0.001;
        let a = loss(x.clone(), &p);
        x[[2, 1]] -= 0.002;
        assert!(((a - loss(x, &p)) / 0.002 - dx[[2, 1]]).abs() < 0.002);
    }
}
