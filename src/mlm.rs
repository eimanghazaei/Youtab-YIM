//! Shared FP32 masked language encoder with tied input and output weights.
mod block;
mod frozen;
pub use frozen::{Adjustment, Score};
mod snapshot;
use ndarray::Array2;

type Mat = Array2<f32>;
type Checked<T> = Result<T, &'static str>;
const MASK: usize = 256;

struct Random(u64);
impl Random {
    fn uniform(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 40) as f32 / 16777216.
    }
}

/// The CPU experiment is smaller than the section 4.1 target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Pilot,
    Section4,
}
impl Shape {
    fn dimensions(self) -> (usize, usize, usize, usize, usize) {
        match self {
            Self::Pilot => (64, 4, 160, 2, 4096),
            Self::Section4 => (512, 8, 1408, 12, 32768),
        }
    }
}

/// Original token IDs and unique prediction positions, in ascending order.
pub struct Sample {
    pub ids: Vec<usize>,
    pub positions: Vec<usize>,
}

/// Loss in nats per masked token and pre-clipping global gradient norm.
#[derive(Debug)]
pub struct Stats {
    pub loss: f32,
    pub masked: usize,
    pub gradient: Option<f64>,
    /// Per-target confidence and top-1 correctness, only when evaluating.
    pub predictions: Vec<(f32, bool)>,
}

/// A shared bidirectional model, including both Adam moments and dropout state.
pub struct Encoder {
    shape: Shape,
    weights: Vec<Mat>,
    first: Vec<Mat>,
    second: Vec<Mat>,
    random: Random,
    step: u32,
}

fn zeros(params: &[Mat]) -> Vec<Mat> {
    params.iter().map(|p| Mat::zeros(p.dim())).collect()
}

impl Encoder {
    /// Initialize directly in FP32, with no imported or recovered model.
    pub fn new(shape: Shape, seed: u64) -> Self {
        let (d, _, ff, layers, vocab) = shape.dimensions();
        let mut random = Random(seed);
        let mut init = |rows, cols, scale: f32| {
            Mat::from_shape_fn((rows, cols), |_| (random.uniform() * 2. - 1.) * scale)
        };
        let mut weights = vec![init(vocab, d, 0.07)];
        for _ in 0..layers {
            weights.push(Mat::ones((1, d)));
            for _ in 0..4 {
                weights.push(init(d, d, (1. / d as f32).sqrt()));
            }
            weights.push(Mat::ones((1, d)));
            weights.push(init(d, ff, (2. / d as f32).sqrt()));
            weights.push(init(d, ff, (2. / d as f32).sqrt()));
            weights.push(init(ff, d, (1. / ff as f32).sqrt()));
        }
        Self {
            shape,
            first: zeros(&weights),
            second: zeros(&weights),
            weights,
            random,
            step: 0,
        }
    }

    /// Number of completed Adam updates.
    pub fn step(&self) -> u32 {
        self.step
    }

    fn validate(&self, ids: &[usize]) -> Checked<()> {
        if ids.is_empty()
            || ids.len() > 2048
            || ids
                .iter()
                .any(|&v| v == MASK || v >= self.weights[0].nrows())
        {
            return Err("invalid text input");
        }
        Ok(())
    }

    fn forward(
        &self,
        ids: &[usize],
        random: &mut Random,
        training: bool,
        ends: &[usize],
    ) -> (Mat, Vec<block::Cache>) {
        let (d, heads, ..) = self.shape.dimensions();
        let mut x = Mat::from_shape_fn((ids.len(), d), |(i, j)| self.weights[0][[ids[i], j]]);
        let mut cache = Vec::new();
        for p in self.weights[1..].as_chunks::<9>().0 {
            let (y, c) = block::forward(x, p, heads, random, training, ends);
            x = y;
            if training {
                cache.push(c);
            }
        }
        (x, cache)
    }

    /// Contextual features without masking or dropout.
    pub fn encode(&self, ids: &[usize]) -> Checked<Array2<f32>> {
        self.validate(ids)?;
        let x = self.forward(ids, &mut Random(0), false, &[ids.len()]).0;
        if x.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite text states");
        }
        Ok(x)
    }

    /// Train one batch or measure its loss with all optimizer and RNG state frozen.
    pub fn batch(&mut self, samples: &[Sample], train: bool) -> Checked<Stats> {
        let (d, _, _, _, vocab) = self.shape.dimensions();
        if samples.is_empty() || samples.len() > 64 || self.step >= 1_000_000 {
            return Err("batch bounds");
        }
        let mut count = 0;
        let mut tokens = 0;
        for s in samples {
            self.validate(&s.ids)?;
            if s.positions.is_empty()
                || s.positions.windows(2).any(|p| p[0] >= p[1])
                || s.positions.iter().any(|&n| n >= s.ids.len())
            {
                return Err("mask position");
            }
            count += s.positions.len();
            tokens += s.ids.len();
        }
        if count > 256 || tokens > 2048 {
            return Err("token budget");
        }
        let mut rng = Random(self.random.0);
        let mut hidden = Mat::zeros((count, d));
        let mut targets = Vec::new();
        // Pack only the full model. Preserve the pilot RNG sequence.
        let mut tape = Vec::new();
        let stride = if self.shape == Shape::Pilot {
            1
        } else {
            samples.len()
        };
        for group in samples.chunks(stride) {
            let mut ids = Vec::new();
            let mut ends = Vec::new();
            let mut positions = Vec::new();
            for s in group {
                let base = ids.len();
                ids.extend_from_slice(&s.ids);
                ends.push(ids.len());
                for &i in &s.positions {
                    targets.push(s.ids[i]);
                    ids[base + i] = MASK;
                    positions.push(base + i);
                }
            }
            let (x, c) = self.forward(&ids, &mut rng, train, &ends);
            for (j, &i) in positions.iter().enumerate() {
                hidden
                    .row_mut(targets.len() - positions.len() + j)
                    .assign(&x.row(i));
            }
            if train {
                tape.push((ids, c, positions));
            }
        }
        let mut delta = hidden.dot(&self.weights[0].t());
        let mut loss = 0.;
        let mut predictions = Vec::new();
        for (mut row, target) in delta.rows_mut().into_iter().zip(targets) {
            let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            loss += peak - row[target];
            row.mapv_inplace(|v| (v - peak).exp());
            let total = row.sum();
            loss += total.ln();
            row /= total;
            if !train {
                let (best, &confidence) = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .ok_or("empty logits")?;
                predictions.push((confidence, best == target));
            }
            row[target] -= 1.;
        }
        loss /= count as f32;
        if !loss.is_finite() {
            return Err("nonfinite MLM loss");
        }
        let mut stats = Stats {
            loss,
            masked: count,
            gradient: None,
            predictions,
        };
        if !train {
            return Ok(stats);
        }
        delta /= count as f32;
        let mut g = zeros(&self.weights);
        g[0] = delta.t().dot(&hidden).as_standard_layout().to_owned();
        let upstream = delta.dot(&self.weights[0]);
        let mut index = 0;
        for (ids, cache, positions) in tape {
            let mut dx = Mat::zeros((ids.len(), d));
            for i in positions {
                dx.row_mut(i).assign(&upstream.row(index));
                index += 1;
            }
            for (layer, c) in cache.into_iter().enumerate().rev() {
                let lo = 1 + 9 * layer;
                dx = block::backward(c, &self.weights[lo..lo + 9], &mut g[lo..lo + 9], dx);
            }
            for (i, id) in ids.into_iter().enumerate() {
                g[0].row_mut(id).scaled_add(1., &dx.row(i));
            }
        }
        debug_assert_eq!(g[0].nrows(), vocab);
        let norm = g
            .iter()
            .flat_map(|m| m.iter())
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        if !norm.is_finite() {
            return Err("nonfinite gradients");
        }
        self.step += 1;
        self.random = rng;
        let clip = (1. / norm.max(1.)) as f32;
        // The larger residual stack uses a gradual warmup and inverse square root decay.
        let lr = match self.shape {
            Shape::Pilot => 0.001,
            Shape::Section4 => {
                let t = self.step as f32 / 200.;
                0.00015 * t.min(1. / t.sqrt())
            }
        };
        let a = 1. - 0.9f32.powi(self.step as i32);
        let b = 1. - 0.999f32.powi(self.step as i32);
        for (((p, m), v), grad) in self
            .weights
            .iter_mut()
            .zip(&mut self.first)
            .zip(&mut self.second)
            .zip(g)
        {
            ndarray::Zip::from(p)
                .and(m)
                .and(v)
                .and(&grad)
                .for_each(|p, m, v, &grad| {
                    let z = grad * clip;
                    *m = 0.9 * *m + 0.1 * z;
                    *v = 0.999 * *v + 0.001 * z * z;
                    *p -= lr * (*m / a) / ((*v / b).sqrt() + 1e-8);
                });
        }
        stats.gradient = Some(norm);
        Ok(stats)
    }
}
