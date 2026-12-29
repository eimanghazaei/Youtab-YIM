//! Full-coverage classification metrics on a fixed label set.
use serde::Serialize;

/// Aggregate confusion counts. Rows are targets and columns are predictions.
#[derive(Serialize)]
pub struct Metrics {
    pub confusion: Vec<Vec<usize>>,
    pub macro_f1: f64,
    pub top1: f64,
    pub recall5: f64,
    pub ece: f64,
    pub rows: usize,
}

/// Evaluate all rows without abstention. Expected calibration error uses ten bins.
pub fn score(logits: &crate::tensor::Matrix, targets: &[usize]) -> Result<Metrics, &'static str> {
    let (rows, classes) = logits.shape();
    if rows != targets.len() || classes > 512 || targets.iter().any(|&y| y >= classes) {
        return Err("metric shape");
    }
    let mut confusion = vec![vec![0usize; classes]; classes];
    let mut hits = 0;
    let mut recall = 0;
    let mut bins = [0f64; 10];
    let mut order: Vec<_> = (0..classes).collect();
    for (x, &y) in logits.data().chunks_exact(classes).zip(targets) {
        order.sort_unstable_by(|&a, &b| x[b].total_cmp(&x[a]).then(a.cmp(&b)));
        let predicted = order[0];
        confusion[y][predicted] += 1;
        hits += usize::from(predicted == y);
        recall += usize::from(order.iter().take(5).any(|&i| i == y));
        let confidence = 1.
            / x.iter()
                .map(|&v| (f64::from(v) - f64::from(x[predicted])).exp())
                .sum::<f64>();
        bins[((confidence * 10.) as usize).min(9)] += confidence - f64::from(y == predicted);
    }
    let mut macro_f1 = 0.;
    for i in 0..classes {
        let denom =
            confusion[i].iter().sum::<usize>() + confusion.iter().map(|row| row[i]).sum::<usize>();
        if denom > 0 {
            macro_f1 += 2. * confusion[i][i] as f64 / denom as f64
        }
    }
    Ok(Metrics {
        confusion,
        rows,
        macro_f1: macro_f1 / classes as f64,
        top1: hits as f64 / rows as f64,
        recall5: recall as f64 / rows as f64,
        ece: bins.iter().map(|v| v.abs()).sum::<f64>() / rows as f64,
    })
}
