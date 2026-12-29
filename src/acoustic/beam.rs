//! Width-four token-duration search for the Persian Zapformer.
//! Search uses only the standalone master and no external language model.
use super::*;
use std::collections::BTreeMap;

const WIDTH: usize = 4;
const MAX_STAYS: usize = 5;

#[derive(Clone, Default)]
struct Path {
    mass: f32,
    tokens: Vec<(usize, usize)>,
}

fn merge(paths: &mut Vec<Path>, next: Path) {
    if let Some(old) = paths.iter_mut().find(|p| {
        p.tokens
            .iter()
            .map(|x| x.1)
            .eq(next.tokens.iter().map(|x| x.1))
    }) {
        let diff = (old.mass - next.mass).abs();
        // Keep the first alignment for the prefix, as in the reference.
        // A log-sum across paths is not the score of any one alignment.
        old.mass = old.mass.max(next.mass) + (-diff).exp().ln_1p();
    } else {
        paths.push(next);
    }
}

fn history(path: &Path) -> [usize; 6] {
    let mut ids = [0; 6];
    for (slot, (_, id)) in ids.iter_mut().rev().zip(path.tokens.iter().rev()) {
        *slot = *id;
    }
    ids
}

fn log_softmax(row: &mut [f32]) -> Result<()> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z = row.iter().map(|x| (x - max).exp()).sum::<f32>().ln();
    if !z.is_finite() {
        return Err("invalid beam score");
    }
    for v in row {
        *v = (*v - max) - z;
    }
    Ok(())
}

fn choices(tokens: &mut [f32], durations: &mut [f32]) -> Result<Vec<(f32, usize, usize)>> {
    log_softmax(tokens)?;
    log_softmax(durations)?;
    let mut top = Vec::with_capacity(WIDTH + 1);
    for (id, &score) in tokens.iter().enumerate() {
        let idx = top.partition_point(|&(v, _)| v >= score);
        if idx < WIDTH {
            top.insert(idx, (score, id));
            top.truncate(WIDTH);
        }
    }
    let mut pairs = Vec::new();
    for (v, id) in top {
        for (d, &s) in durations.iter().enumerate() {
            if id != 0 || d != 0 {
                pairs.push((v + s, id, d));
            }
        }
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    pairs.truncate(WIDTH);
    Ok(pairs)
}

struct Predictor<'a> {
    w: Weights<'a>,
    table: BTreeMap<[usize; 6], Vec<f32>>,
}

impl Predictor<'_> {
    fn joint(&mut self, frame: ndarray::ArrayView1<f32>, paths: &[Path]) -> Result<(Mat, Mat)> {
        let mut hidden = Mat::zeros((paths.len(), frame.len()));
        // Flush the bounded memo table instead of retaining arbitrary input prefixes.
        if self.table.len() > 256 {
            self.table.clear();
        }
        for (mut row, p) in hidden.rows_mut().into_iter().zip(paths) {
            let ctx = history(p);
            if let std::collections::btree_map::Entry::Vacant(slot) = self.table.entry(ctx) {
                let mut y = predict(self.w.0, &ctx.map(Some))?;
                for (a, b) in y.iter_mut().zip(self.w.get("lang_dec.weight")?) {
                    *a += b;
                }
                let input = Mat::from_shape_vec((1, 512), y).map_err(|_| "decoder layout")?;
                let state = self.w.linear("joiner.decoder_proj", &input)?;
                slot.insert(state.row(0).to_vec());
            }
            let decoder = self.table.get(&ctx).ok_or("decoder state")?;
            for ((dst, x), y) in row.iter_mut().zip(frame).zip(decoder) {
                *dst = (*x + *y).tanh();
            }
        }
        Ok((
            self.w.linear("joiner.output_linear", &hidden)?,
            self.w.linear("joiner.duration_linear", &hidden)?,
        ))
    }
}

/// Decode a complete bounded utterance with the standalone Persian model.
/// Equal token prefixes at the same time are merged by summing probabilities.
pub fn decode_persian_beam(master: &Master, states: &[[f32; 512]]) -> Result<Transcript> {
    if master.pieces.len() != 1056
        || states.is_empty()
        || states.len() > 750
        || states.iter().flatten().any(|x| !x.is_finite())
    {
        return Err("invalid Persian states");
    }
    let w = Weights(master);
    let input = Mat::from_shape_vec((states.len(), 512), states.as_flattened().to_vec())
        .map_err(|_| "frame shape")?;
    let projected = w.linear("joiner.encoder_proj", &input)?;
    if projected.iter().any(|v| !v.is_finite()) {
        return Err("encoder projection overflow");
    }
    let mut predictor = Predictor {
        w,
        table: BTreeMap::new(),
    };
    let mut queue = vec![Vec::<Path>::new(); states.len() + 1];
    queue[0].push(Path::default());
    for (time, frame) in projected.outer_iter().enumerate() {
        let mut live = std::mem::take(&mut queue[time]);
        for round in 0..=MAX_STAYS {
            if live.is_empty() {
                break;
            }
            live.sort_by(|a, b| b.mass.total_cmp(&a.mass));
            live.truncate(WIDTH);
            let (mut tokens, mut durations) = predictor.joint(frame, &live)?;
            let mut same = Vec::new();
            for (i, p) in live.iter().enumerate() {
                let mut t = tokens.row_mut(i);
                let mut d = durations.row_mut(i);
                for (score, id, jump) in choices(
                    t.as_slice_mut().ok_or("token layout")?,
                    d.as_slice_mut().ok_or("duration layout")?,
                )? {
                    let mut next = p.clone();
                    next.mass += score;
                    if id != 0 {
                        next.tokens.push((time, id));
                    }
                    if jump == 0 && round < MAX_STAYS {
                        merge(&mut same, next);
                    } else {
                        merge(&mut queue[(time + jump.max(1)).min(states.len())], next);
                    }
                }
            }
            live = same;
        }
    }
    let best = queue
        .pop()
        .and_then(|done| done.into_iter().max_by(|a, b| a.mass.total_cmp(&b.mass)))
        .ok_or("no complete path")?;
    Ok(render(master, best.tokens))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merge_by_tokens_and_forbid_stalling_blank() {
        let mut paths = Vec::new();
        for t in 0..2 {
            merge(
                &mut paths,
                Path {
                    mass: 0.5f32.ln(),
                    tokens: vec![(t, 100)],
                },
            );
        }
        assert_eq!(paths.len(), 1);
        assert!(paths[0].mass.abs() < 1e-6);
        assert_eq!(history(&paths[0]), [0, 0, 0, 0, 0, 100]);
        let results = choices(&mut [3., 1., 0.], &mut [7., 1., 1.]).unwrap();
        assert!(results.iter().all(|&(_, id, d)| id > 0 || d > 0));
        assert!(log_softmax(&mut [f32::NAN]).is_err());
    }
}
