//! CPU development baseline. No test-set evaluation or runtime model dependency.
mod support;
use std::collections::BTreeSet;
use support::{create_local, Run};
use yim::{
    corpus::{massive, Example},
    metrics::score,
    tensor::Matrix,
    text::features,
    training::Head,
};

fn batch(rows: &[Example], labels: &[&str], trigrams: bool) -> Run<(Matrix, Vec<usize>)> {
    let mut data = Vec::new();
    let mut targets = Vec::new();
    for row in rows {
        data.extend(features(&row.text, trigrams)?);
        targets.push(
            labels
                .binary_search(&row.label.as_str())
                .map_err(|_| "unknown dev label")?,
        );
    }
    Ok((Matrix::new(rows.len(), 512, data)?, targets))
}

fn main() -> Run<()> {
    let all = massive()?;
    for data in &all {
        let labels: Vec<_> = data
            .train
            .iter()
            .map(|x| x.label.as_str())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if labels.len() != 60 {
            return Err("label coverage".into());
        }
        for trigrams in [false, true] {
            let version = format!(
                "massive-1.1-{}-{}-v1",
                data.language,
                if trigrams { "word3" } else { "word" }
            );
            let mut head = Head::new(512, labels.len(), 42, &version, 0.5, 0.9)?;
            let (dev, y) = batch(&data.dev, &labels, trigrams)?;
            let pre = score(&head.logits(&dev)?, &y)?;
            let mut losses = Vec::new();
            let mut max_gradient = 0.0_f64;
            for _ in 0..3 {
                let mut total = 0.;
                for chunk in data.train.chunks(64) {
                    let (x, targets) = batch(chunk, &labels, trigrams)?;
                    total += head.train(&x, &targets)? * chunk.len() as f32;
                    max_gradient = max_gradient.max(head.velocity_norm());
                }
                losses.push(total / data.train.len() as f32);
            }
            let mut bytes = Vec::new();
            let digest = head.save(&mut bytes)?;
            let restored = Head::resume(bytes.as_slice(), digest, &version)?;
            if restored != head {
                return Err("checkpoint round trip".into());
            }
            let logits = restored.logits(&dev)?;
            let (loss, _) = logits.cross_entropy(&y)?;
            let eval = score(&logits, &y)?;
            let hash = digest
                .iter()
                .map(|x| format!("{x:02x}"))
                .collect::<String>();
            let report = serde_json::json!({"version":version,"seed":42,"epochs":3,"batch":64,"momentum":0.9,"rate":0.5,
                "position":head.position(),"train_rows":data.train.len(),"labels":labels,"train_loss":losses,
                "dev_loss":loss,"max_velocity_norm":max_gradient,"baseline_f1":pre.macro_f1,"metrics":eval,"sha256":hash});
            let stem = format!("{version}-{}", &hash[..12]);
            create_local(&format!("{stem}.ckpt"), &bytes)?;
            create_local(
                &format!("{stem}.json"),
                &serde_json::to_vec_pretty(&report)?,
            )?;
            println!("{stem} train={} dev={} loss={losses:?} dev_loss={loss:.5} init_f1={:.4} macro_f1={:.4} acc={:.4} r5={:.4} ece={:.4} max_velocity={max_gradient:.4}",
                data.train.len(),y.len(),pre.macro_f1,eval.macro_f1,eval.top1,eval.recall5,eval.ece);
        }
    }
    Ok(())
}
