//! Small reference classification head with replayable SGD state.
//! This is separate from ASR initialization. It never imports external speech weights.
use crate::tensor::Matrix;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};

const MAX_SNAPSHOT: u64 = 16 * 1024 * 1024;

/// Optimizer, seeded initialization, sampler position and data binding.
#[derive(Serialize, PartialEq, Debug)]
pub struct Head {
    version: u32,
    dataset: String,
    seed: u64,
    cursor: u64,
    step: u64,
    rate: f32,
    momentum: f32,
    weights: Matrix,
    velocity: Matrix,
}

impl Head {
    /// Seeded deterministic initialization for a newly learned classifier.
    pub fn new(
        features: usize,
        classes: usize,
        seed: u64,
        dataset: &str,
        rate: f32,
        momentum: f32,
    ) -> Result<Self, &'static str> {
        let count = features
            .checked_mul(classes)
            .filter(|n| *n > 0 && *n <= 262144)
            .ok_or("head size")?;
        let mut state = seed;
        let values = (0..count)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((state >> 40) as f32 / 16777216.0 - 0.5) * 0.02
            })
            .collect();
        let head = Self {
            version: 1,
            dataset: dataset.into(),
            seed,
            cursor: 0,
            step: 0,
            rate,
            momentum,
            weights: Matrix::new(features, classes, values)?,
            velocity: Matrix::new(features, classes, vec![0.; count])?,
        };
        head.check(dataset)?;
        Ok(head)
    }
    fn check(&self, dataset: &str) -> Result<(), &'static str> {
        if self.version != 1
            || self.dataset != dataset
            || dataset.trim().is_empty()
            || dataset.len() > 128
            || self.velocity.shape() != self.weights.shape()
            || self.weights.shape().1 < 2
            || self.weights.data().len() > 262144
            || self.cursor < self.step
            || self.rate <= 0.
            || !self.rate.is_finite()
            || !(0.0..1.0).contains(&self.momentum)
        {
            return Err("invalid optimizer state");
        }
        Ok(())
    }
    /// Number of updates and examples consumed in caller-supplied order.
    pub fn position(&self) -> (u64, u64) {
        (self.step, self.cursor)
    }
    /// Euclidean norm of the last momentum vector. With zero momentum this is the gradient norm.
    pub fn velocity_norm(&self) -> f64 {
        self.velocity
            .data()
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt()
    }
    /// Return unnormalized class scores.
    pub fn logits(&self, batch: &Matrix) -> Result<Matrix, &'static str> {
        batch.matmul(&self.weights)
    }
    /// One atomic step. Invalid gradients leave all state untouched.
    pub fn train(&mut self, batch: &Matrix, labels: &[usize]) -> Result<f32, &'static str> {
        let (loss, grad) = self.logits(batch)?.cross_entropy(labels)?;
        let gradient = batch.transpose().matmul(&grad)?;
        let (rows, cols) = self.weights.shape();
        let velocity = Matrix::new(
            rows,
            cols,
            self.velocity
                .data()
                .iter()
                .zip(gradient.data())
                .map(|(v, g)| self.momentum * v + g)
                .collect(),
        )?;
        let weights = Matrix::new(
            rows,
            cols,
            self.weights
                .data()
                .iter()
                .zip(velocity.data())
                .map(|(w, v)| w - self.rate * v)
                .collect(),
        )?;
        let cursor = self
            .cursor
            .checked_add(labels.len() as u64)
            .ok_or("cursor overflow")?;
        let step = self.step.checked_add(1).ok_or("step overflow")?;
        self.weights = weights;
        self.velocity = velocity;
        self.cursor = cursor;
        self.step = step;
        Ok(loss)
    }
    /// Serialize a bounded snapshot. Store the returned digest with trusted run metadata.
    pub fn save(&self, mut output: impl Write) -> Result<[u8; 32], &'static str> {
        let data = serde_json::to_vec(self).map_err(|_| "snapshot")?;
        if data.len() as u64 > MAX_SNAPSHOT {
            return Err("snapshot limit");
        }
        output.write_all(&data).map_err(|_| "write snapshot")?;
        output.flush().map_err(|_| "flush snapshot")?;
        Ok(Sha256::digest(&data).into())
    }
    /// Verify the expected digest and dataset before resuming the optimizer.
    pub fn resume(
        input: impl Read,
        expected: [u8; 32],
        dataset: &str,
    ) -> Result<Self, &'static str> {
        let mut bytes = Vec::new();
        input
            .take(MAX_SNAPSHOT + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| "read snapshot")?;
        if bytes.len() as u64 > MAX_SNAPSHOT || Sha256::digest(&bytes)[..] != expected {
            return Err("snapshot integrity");
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Snapshot {
            version: u32,
            dataset: String,
            seed: u64,
            cursor: u64,
            step: u64,
            rate: f32,
            momentum: f32,
            weights: Matrix,
            velocity: Matrix,
        }
        let Snapshot {
            version,
            dataset: binding,
            seed,
            cursor,
            step,
            rate,
            momentum,
            weights,
            velocity,
        } = serde_json::from_slice(&bytes).map_err(|_| "snapshot schema")?;
        let head = Self {
            version,
            dataset: binding,
            seed,
            cursor,
            step,
            rate,
            momentum,
            weights,
            velocity,
        };
        head.check(dataset)?;
        Ok(head)
    }
}
