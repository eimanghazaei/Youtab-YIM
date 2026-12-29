//! TinyASR-style 16 kHz log-mel features for short mono PCM chunks.
//! Independent Rust implementation using a radix-two complex FFT.
use std::f32::consts::TAU;

const FRAME: usize = 400;
const HOP: usize = 160;
const FFT: usize = 512;
const LIMIT: usize = 480000;

/// One 10 ms step with 80 mel energy bins.
pub type Features = [f32; 80];

fn spectrum(samples: &[f32; FRAME]) -> [f32; 256] {
    let mut bins = [(0.0, 0.0); FFT];
    for (i, &sample) in samples.iter().enumerate() {
        bins[i.reverse_bits() >> (usize::BITS - 9)].0 = sample;
    }
    for level in 1..=9 {
        let width = 1 << level;
        for offset in 0..width / 2 {
            let (sin, cos) = (-TAU * offset as f32 / width as f32).sin_cos();
            for pair in bins.chunks_exact_mut(width) {
                let (a, b) = pair[offset];
                let (c, d) = pair[offset + width / 2];
                let re = cos * c - sin * d;
                let im = sin * c + cos * d;
                pair[offset] = (a + re, b + im);
                pair[offset + width / 2] = (a - re, b - im);
            }
        }
    }
    std::array::from_fn(|i| bins[i].0.powi(2) + bins[i].1.powi(2))
}

/// Bounded utterance state. Each frame is emitted once, in chronological order.
pub struct Frontend {
    pcm: Vec<i16>,
    next: usize,
    window: [f32; FRAME],
    filters: [Vec<(usize, f32)>; 80],
}
impl Default for Frontend {
    fn default() -> Self {
        let mel = |hz: f64| (hz / 700.).ln_1p();
        let delta = (mel(7600.) - mel(20.)) / 81.;
        let filters = std::array::from_fn(|band| {
            let center = mel(20.) + (band + 1) as f64 * delta;
            (0..256)
                .filter_map(|i| {
                    let weight = 1. - (mel(i as f64 * 16000. / 512.) - center).abs() / delta;
                    (weight > 0.).then_some((i, weight as f32))
                })
                .collect()
        });
        Self {
            pcm: Vec::new(),
            next: 0,
            filters,
            window: std::array::from_fn(|i| {
                (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / 399.).cos()).powf(0.85) as f32
            }),
        }
    }
}

impl Frontend {
    /// Accept mono PCM for at most 30 seconds. Reject unresampled inputs.
    pub fn push(&mut self, rate: u32, pcm: &[i16]) -> Result<Vec<Features>, &'static str> {
        if rate != 16000 || pcm.len() > LIMIT - self.pcm.len() {
            return Err("unsupported PCM");
        }
        self.pcm.extend_from_slice(pcm);
        let ready = (self.pcm.len() + 40).saturating_sub(160) / HOP;
        Ok(self.until(ready))
    }
    /// Mirror the right edge at finalization. Reject sub-frame recordings.
    pub fn finish(mut self) -> Result<Vec<Features>, &'static str> {
        if self.pcm.len() < 80 {
            return Err("insufficient PCM");
        }
        Ok(self.until((self.pcm.len() + HOP / 2) / HOP))
    }
    fn until(&mut self, end: usize) -> Vec<Features> {
        let mut frames = Vec::with_capacity(end - self.next);
        let len = self.pcm.len();
        for index in self.next..end {
            let mut frame = std::array::from_fn(|i| {
                let position = (index * HOP + i + 2 * len - 120) % (2 * len);
                let sample = position.min(2 * len - 1 - position);
                f32::from(self.pcm[sample]) / 32768.
            });
            let mean = frame.iter().sum::<f32>() / FRAME as f32;
            let mut last = frame[0] - mean;
            for (value, weight) in frame.iter_mut().zip(self.window.iter()) {
                let centered = *value - mean;
                *value = (centered - 0.97 * last) * weight;
                last = centered;
            }
            let power = spectrum(&frame);
            frames.push(std::array::from_fn(|band| {
                self.filters[band]
                    .iter()
                    .map(|&(i, w)| power[i] * w)
                    .sum::<f32>()
                    .max(f32::EPSILON)
                    .ln()
            }));
        }
        self.next = end;
        frames
    }
}
