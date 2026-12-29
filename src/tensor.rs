//! Checked, contiguous CPU matrices for small reference operators.
use serde::{Deserialize, Serialize};

/// Maximum working matrix size in elements. No implicit broadcasting.
pub const MAX_ELEMENTS: usize = 4_194_304;
/// Finite row-major FP32 matrix.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Wire")]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}
impl TryFrom<Wire> for Matrix {
    type Error = &'static str;
    fn try_from(value: Wire) -> Result<Self, Self::Error> {
        Self::new(value.rows, value.cols, value.data)
    }
}

impl Matrix {
    /// Check dimensions, total length and finiteness before accepting storage.
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, &'static str> {
        if rows == 0
            || cols == 0
            || rows.checked_mul(cols) != Some(data.len())
            || data.len() > MAX_ELEMENTS
        {
            return Err("invalid shape");
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite tensor");
        }
        Ok(Self { rows, cols, data })
    }
    /// Return the batch and feature dimensions.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
    /// Borrow contiguous values.
    pub fn data(&self) -> &[f32] {
        &self.data
    }
    /// Transpose without modifying the source.
    pub fn transpose(&self) -> Self {
        let mut data = vec![0.; self.data.len()];
        for (i, &v) in self.data.iter().enumerate() {
            data[(i % self.cols) * self.rows + i / self.cols] = v;
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            data,
        }
    }
    /// Compute A times B with explicit allocation and work limits.
    pub fn matmul(&self, rhs: &Self) -> Result<Self, &'static str> {
        if self.cols != rhs.rows {
            return Err("inner dimension");
        }
        let size = self.rows.checked_mul(rhs.cols).ok_or("size")?;
        if size > MAX_ELEMENTS || size.saturating_mul(self.cols) > 128_000_000 {
            return Err("work limit");
        }
        let mut data = vec![0.; size];
        for (a, row) in self
            .data
            .chunks_exact(self.cols)
            .zip(data.chunks_exact_mut(rhs.cols))
        {
            for (&factor, b) in a.iter().zip(rhs.data.chunks_exact(rhs.cols)) {
                for (out, &v) in row.iter_mut().zip(b) {
                    *out += factor * v;
                }
            }
        }
        Self::new(self.rows, rhs.cols, data)
    }
    /// Gradient with respect to both inputs of A times B.
    pub fn backward(&self, rhs: &Self, upstream: &Self) -> Result<(Self, Self), &'static str> {
        if self.cols != rhs.rows || upstream.shape() != (self.rows, rhs.cols) {
            return Err("gradient shape");
        }
        Ok((
            upstream.matmul(&rhs.transpose())?,
            self.transpose().matmul(upstream)?,
        ))
    }
    /// Stable mean cross-entropy and gradient with respect to logits.
    pub fn cross_entropy(&self, labels: &[usize]) -> Result<(f32, Self), &'static str> {
        if labels.len() != self.rows || labels.iter().any(|&i| i >= self.cols) {
            return Err("label range");
        }
        let mut loss = 0.;
        let mut grad = Vec::with_capacity(self.data.len());
        let scale = 1. / self.rows as f32;
        for (row, &y) in self.data.chunks_exact(self.cols).zip(labels) {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|x| (x - max).exp()).sum();
            loss += (sum.ln() + (max - row[y])) * scale;
            grad.extend(
                row.iter()
                    .enumerate()
                    .map(|(i, x)| ((x - max).exp() / sum - f32::from(i == y)) * scale),
            );
        }
        if !loss.is_finite() {
            return Err("nonfinite loss");
        }
        Ok((loss, Self::new(self.rows, self.cols, grad)?))
    }
}
