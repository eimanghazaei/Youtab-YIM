//! Experimental per-channel output correction. The encoder is borrowed immutably.
use super::{Encoder, Mat, Random, Sample, MASK};

/// FP32 residual scales. A zero scale preserves the pretrained representation.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Adjustment(Vec<f32>);

/// One masked batch, with gradients reported before global clipping.
#[derive(Default)]
pub struct Score {
    pub hits: usize,
    pub count: usize,
    pub loss: f32,
    pub gradient: f32,
    pub calibration: [f32; 10],
}

impl Adjustment {
    /// Start at the exact base model output.
    pub fn identity(model: &Encoder) -> Self {
        Self(vec![0.; model.weights[0].ncols()])
    }

    /// Predict the masked targets. A zero rate performs evaluation only.
    pub fn step(
        &mut self,
        model: &Encoder,
        batch: &[Sample],
        rate: f32,
    ) -> Result<Score, &'static str> {
        let w = &model.weights[0];
        if self.0.len() != w.ncols()
            || self.0.iter().any(|a| !a.is_finite() || a.abs() > 0.1)
            || !(0.0..=0.01).contains(&rate)
            || batch.is_empty()
            || batch.len() > 64
        {
            return Err("adapter configuration");
        }
        let mut ids = vec![];
        let mut ends = vec![];
        let mut targets = vec![];
        for s in batch {
            model.validate(&s.ids)?;
            if s.positions.is_empty()
                || s.positions.windows(2).any(|p| p[0] >= p[1])
                || targets.len() + s.positions.len() > 256
                || ids.len() + s.ids.len() > 2048
            {
                return Err("batch bounds");
            }
            let offset = ids.len();
            ids.extend_from_slice(&s.ids);
            for &pos in &s.positions {
                let token = *s.ids.get(pos).ok_or("target")?;
                targets.push((offset + pos, token));
                ids[offset + pos] = MASK;
            }
            ends.push(ids.len());
        }
        let x = model.forward(&ids, &mut Random(0), false, &ends).0;
        let n = targets.len();
        let h = Mat::from_shape_fn((n, w.ncols()), |(i, j)| {
            x[[targets[i].0, j]] * (1. + self.0[j])
        });
        let mut logits = h.dot(&w.t());
        let mut stats = Score {
            count: n,
            ..Default::default()
        };
        for (mut row, &(_, target)) in logits.rows_mut().into_iter().zip(&targets) {
            let (best, &peak) = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .ok_or("empty")?;
            let gap = peak - row[target];
            row.mapv_inplace(|v| (v - peak).exp());
            let sum = row.sum();
            stats.loss += gap + sum.ln();
            row /= sum;
            stats.hits += usize::from(best == target);
            stats.calibration[((row[best] * 10.) as usize).min(9)] +=
                row[best] - f32::from(best == target);
            row[target] -= 1.;
        }
        stats.loss /= n as f32;
        if !stats.loss.is_finite() {
            return Err("nonfinite loss");
        }
        if rate > 0. {
            let dx = logits.dot(w);
            let mut grad = vec![0.; w.ncols()];
            for (i, &(p, _)) in targets.iter().enumerate() {
                for (j, g) in grad.iter_mut().enumerate() {
                    *g += dx[[i, j]] * x[[p, j]] / n as f32;
                }
            }
            stats.gradient = grad.iter().map(|g| g * g).sum::<f32>().sqrt();
            if !stats.gradient.is_finite() {
                return Err("nonfinite gradient");
            }
            for (a, g) in self.0.iter_mut().zip(grad) {
                *a = (*a - rate * (g / stats.gradient.max(1.) + 0.01 * *a)).clamp(-0.1, 0.1);
            }
        }
        Ok(stats)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_is_baseline_training_preserves_encoder() {
        let mut m = Encoder::new(super::super::Shape::Pilot, 42);
        let before = m.save(std::io::sink(), [1; 32]).unwrap();
        let b = [Sample {
            ids: vec![4, 7, 9],
            positions: vec![1],
        }];
        let mut a = Adjustment::identity(&m);
        let base = m.batch(&b, false).unwrap();
        let s = a.step(&m, &b, 0.).unwrap();
        assert!((s.loss - base.loss).abs() < 0.00001);
        assert_eq!(s.hits, usize::from(base.predictions[0].1));
        assert!(a.step(&m, &b, 0.005).unwrap().gradient > 0.);
        assert!(a.step(&m, &b, 0.).unwrap().loss < s.loss);
        assert_eq!(before, m.save(std::io::sink(), [1; 32]).unwrap());
        assert!(a.step(&m, &[], 0.).is_err());
        assert!(a.step(&m, &b, f32::NAN).is_err());
        assert!(a
            .step(
                &m,
                &[Sample {
                    ids: vec![3],
                    positions: vec![1]
                }],
                0.
            )
            .is_err());
    }
}
